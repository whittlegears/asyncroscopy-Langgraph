"""The microscope roles on an asyncroscopy MCP server.

The server lists its own tools, and McpScope finds out from that list which roles it can offer. The table SETTINGS says
which tools set and read each role, because the server does not name our roles. When the server publishes the units of
its tools (in its tool action_space), those units are used. Otherwise the units in SETTINGS are.

edmore_scope.EdmoreScope adds the tools that only EDMORE's server has.
"""

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable
from urllib.parse import urlsplit

from fastmcp import FastMCP

from .call_mcp_server import Link
from .roles import ScopeError, roles
from .scope import Backend, Scope, Values
from .settings import is_loopback
from .tiled_data import TiledData


@dataclass(frozen=True)
class Setting:
    """One thing to set and read back: its two tools, and its values in the order the tools take them, each with its usual unit."""

    set_tool: str
    get_tool: str  # get_parameters, when the setting has no tool of its own to read it
    values: dict[str, str]
    unit_varies: bool = False  # the unit differs between microscopes, so only the server can say what it is


SETTINGS = {
    # roles
    "optics.focus": Setting("set_defocus", "get_defocus", {"defocus_m": "m"}),
    "optics.fov": Setting("set_fov", "get_fov", {"fov_m": "m"}),
    "optics.image_shift": Setting("set_image_shift", "get_image_shift", {"x_m": "m", "y_m": "m"}),
    "optics.beam_tilt": Setting(
        "set_beam_tilt", "get_beam_tilt", {"x_rad": "rad", "y_rad": "rad"}, unit_varies=True
    ),
    "optics.intensity": Setting("set_intensity", "get_parameters", {"intensity": ""}),
    "optics.magnification": Setting("set_magnification", "get_parameters", {"magnification": ""}),
    "stage.move": Setting(
        "move_stage", "get_stage", {"x_m": "m", "y_m": "m", "z_m": "m", "a_rad": "deg", "b_rad": "deg"}
    ),
    # what acquire.scan and acquire.spectrum set first
    "imsize": Setting("set_imsize", "get_imsize", {"size": "px"}),
    "dwell_time": Setting("set_dwell_time", "get_dwell_time", {"dwell_s": "s"}),
    "eds_exposure_time": Setting("set_eds_exposure_time", "get_eds_exposure_time", {"exposure_s": "s"}),
}
# The scan and EDS settings can be on a device of their own, beside the microscope.
SHARED_COMMANDS = {
    "set_imsize",
    "get_imsize",
    "set_dwell_time",
    "get_dwell_time",
    "set_scan_region",
    "set_eds_exposure_time",
    "get_eds_exposure_time",
}
# The camera's settings are on a CAMERA device of their own. set_imsize is on SCAN and on CAMERA, so the camera's
# commands are kept under the name camera_<command>.
CAMERA_COMMANDS = {"set_imsize", "set_exposure_time"}
OTHER_COMMANDS = {
    "place_beam",
    "blank_beam",
    "unblank_beam",
    "acquire_scanned_image",
    "acquire_spectrum",
    "acquire_camera_image",
    "acquire_diffraction_image",
}
COMMANDS = (
    SHARED_COMMANDS
    | CAMERA_COMMANDS
    | OTHER_COMMANDS
    | {tool for one in SETTINGS.values() for tool in (one.set_tool, one.get_tool)}
)

# Each unit as the SI unit of the same quantity, and its size in that SI unit.
UNITS = {
    "m": ("m", 1.0),
    "mm": ("m", 1e-3),
    "um": ("m", 1e-6),
    "nm": ("m", 1e-9),
    "pm": ("m", 1e-12),
    "rad": ("rad", 1.0),
    "mrad": ("rad", 1e-3),
    "deg": ("rad", math.pi / 180),
    "s": ("s", 1.0),
    "ms": ("s", 1e-3),
    "us": ("s", 1e-6),
    "ns": ("s", 1e-9),
    "px": ("px", 1.0),
}


class McpScope(Scope):
    """One microscope behind an MCP server. A subclass overrides map_roles to offer more roles."""

    kind = Backend.MCP

    def __init__(self, link: Link | str | FastMCP, device: str | None = None, timeout: float = 60.0) -> None:
        super().__init__()
        self.owned = not isinstance(link, Link)
        self.link = Link(link, timeout=timeout) if self.owned else link
        self.url, self.device = self.link.url, device
        self.local = is_loopback(urlsplit(str(self.url)).hostname)
        self.simulated: bool | None = self.link.about.get("simulated")
        self.acts: dict[str, Callable[..., Values]] = {}
        self.reads: dict[str, Callable[[], Values]] = {}
        self.missing: dict[str, str] = {}  # each role this server cannot offer, and why
        try:
            self.published = self._find_published()
            self.commands = self._find_commands()
            self.data = self._find_data(timeout)
            self.map_roles()
        except BaseException:
            self.close()
            raise
        self.missing = {
            role: self.missing.get(role, "the server has no tool for it")
            for role in roles
            if role not in self.acts
        }

    # ---- what every scope does ----

    def close(self) -> None:
        if self.owned:
            self.link.close()

    def available(self) -> set[str]:
        return set(self.acts)

    @property
    def unreadable(self) -> set[str]:
        return {role for role in self.acts if roles[role].can_read} - set(self.reads)

    def info(self) -> Values:
        return {
            **super().info(),
            "url": str(self.url),
            "device": self.device,
            "simulated": self.simulated,
            "unreadable": sorted(self.unreadable),
            "missing": dict(sorted(self.missing.items())),
        }

    def begin(self, run_id: str, what: str, tools: Any = ()) -> None:
        if self.owned:
            self.link.take_turn(run_id, f"workflow {what}", self.stop_flag)

    def finish(self) -> None:
        try:
            super().finish()
        finally:
            if self.owned:
                self.link.give_turn()

    def _do(self, role: str, args: Values) -> Values:
        return self.acts[role](**args)

    def _get(self, role: str) -> Values:
        if role not in self.reads:
            raise ScopeError(f"this server can set {role} but has no tool that reads it")
        return self.reads[role]()

    # ---- the server's tools ----

    @property
    def offered(self) -> dict[str, Any]:
        return self.link.offered

    @property
    def declared(self) -> dict[str, str]:
        """What the server itself says each of its tools is for."""
        return {tool: action["role"] for tool, action in self.published.items()}

    def call(
        self, tool: str, args: dict[str, Any] | None = None, acts: bool = False, seconds: float = 0.0
    ) -> Any:
        """Call a tool by its whole name. seconds is how much longer than usual it may take."""
        return self.link.call(tool, args, acts, seconds)

    def command(self, command: str, *values: Any, acts: bool = False, seconds: float = 0.0) -> Any:
        """Call the tool for a command, such as set_defocus, with its arguments in the tool's own order."""
        tool = self.commands[command]
        names = self.offered[tool].input_schema.get("properties") or {}
        return self.call(tool, dict(zip(names, values)), acts, seconds)

    def _find_published(self) -> dict[str, dict[str, Any]]:
        """What the server publishes about each tool, with its units. Empty for a server without action_space."""
        if "action_space" not in self.offered:
            return {}
        return {action["tool"]: action for action in self.call("action_space")["actions"]}

    def _find_commands(self) -> dict[str, str]:
        """The tool for each command. A tool is named after its device and command, as in DigitalTwin_set_defocus."""
        found: dict[str, dict[str, str]] = {}  # command -> device -> tool
        for tool in self.offered:
            if self.published.get(tool, {}).get("unsupported"):
                continue
            for command in COMMANDS:
                if tool.endswith(f"_{command}"):
                    found.setdefault(command, {})[tool.removesuffix(f"_{command}")] = tool
        self.device = self._choose_device(found)
        commands = {}
        for command, tools in found.items():
            if command in SHARED_COMMANDS:
                tool = self._on_device(tools, camera=False)
            else:
                tool = tools.get(self.device)
            if tool:
                commands[command] = tool
        for command in CAMERA_COMMANDS:
            tool = self._on_device(found.get(command, {}), camera=True)
            if tool:
                commands[f"camera_{command}"] = tool
        return commands

    def _on_device(self, tools: dict[str, str], camera: bool) -> str | None:
        """The tool of a shared command for the camera or for the rest: the only one, else the SCAN device's or the
        microscope's. None when it cannot be told which."""
        mine = {device: tool for device, tool in tools.items() if ("CAMERA" in device.upper()) == camera}
        if len(mine) > 1:
            mine = (
                {
                    device: tool
                    for device, tool in mine.items()
                    if "SCAN" in device.upper() or device == self.device
                }
                if not camera
                else mine
            )
        if len(mine) > 1 and self.device in mine:
            return mine[self.device]
        return next(iter(mine.values())) if len(mine) == 1 else None

    def _choose_device(self, found: dict[str, dict[str, str]]) -> str | None:
        """The device that is the microscope: the one asked for, or the only one with a command that acts."""
        acting = [
            command
            for command in found
            if command not in SHARED_COMMANDS | CAMERA_COMMANDS and not command.startswith("get_")
        ]
        devices = sorted({device for command in acting for device in found[command]})
        if self.device is None and len(devices) > 1:
            raise ScopeError(
                f"more than one device here could be the microscope: {', '.join(devices)}; choose one with device="
            )
        if self.device is not None and self.device not in devices:
            raise ScopeError(
                f"this server has no microscope called {self.device}; it has {', '.join(devices) or 'none'}"
            )
        return self.device or next(iter(devices), None)

    def _find_data(self, timeout: float) -> TiledData | None:
        address = (self.link.about.get("urls") or {}).get("tiled")
        if not address and "DATA_get_config" in self.offered:
            address = self.call("DATA_get_config").get("uri")
        return TiledData(address, timeout) if address else None

    # ---- which roles the tools can offer ----

    def map_roles(self) -> None:
        """Fill acts, reads and missing from the commands that the server has."""
        self._map_settings()
        self._map_beam()
        self._drop_unimplemented()
        self._map_acquisitions()

    def _map_settings(self) -> None:
        for role, setting in SETTINGS.items():
            if role not in roles:
                continue
            if role == "stage.move":  # it must read the stage to leave the other axes where they are
                offered = self._offer(role, ["move_stage", "get_stage"], self._move_stage, uses=[role])
            else:
                offered = self._offer(role, [setting.set_tool], partial(self._set_role, role), uses=[role])
            if offered and setting.get_tool in self.commands:
                self.reads[role] = partial(self._read_setting, role)

    def _map_beam(self) -> None:
        reported = self._parameters()
        # asyncroscopy's AutoScript microscope reports beam_blanker, its twins beam_blanked
        blanker = "beam_blanker" if "beam_blanker" in reported else "beam_blanked"
        if self._offer("beam.place", ["place_beam"], self._place_beam) and "beam_position" in reported:
            self.reads["beam.place"] = lambda: dict(
                zip(("x", "y"), self.command("get_parameters")["beam_position"])
            )
        if (
            self._offer("beam.blank", ["blank_beam", "unblank_beam"], self._blank_beam)
            and blanker in reported
        ):
            self.reads["beam.blank"] = lambda: {"blanked": bool(self.command("get_parameters")[blanker])}

    def _map_acquisitions(self) -> None:
        """Offer the scan, the spectrum and the camera image. Diffraction stays missing: no tool sets its camera length."""
        self.missing["acquire.diffraction"] = (
            "the server has no tool that sets the camera's size and exposure"
            if "acquire_diffraction_image" in self.commands
            else "the server has no acquire_diffraction_image"
        )
        camera = self._parameters().get("camera")
        if self._offer(
            "acquire.image",
            ["acquire_camera_image", "camera_set_imsize", "camera_set_exposure_time"],
            self._photograph,
        ) and not isinstance(camera, dict):
            del self.acts["acquire.image"]
            self.missing["acquire.image"] = (
                "get_parameters does not report the camera's size and exposure, so a setting that did not take "
                "could not be seen"
            )
        if not self.data:
            for role in ("acquire.scan", "acquire.spectrum", "acquire.image"):
                self.acts.pop(role, None)
                self.missing[role] = (
                    "the server gives a preview picture and no address to read the counts from"
                )
            return
        scan_commands = ["acquire_scanned_image", "set_dwell_time", "set_fov", "get_fov"]
        if "get_dwell_time" not in self.commands and not self._scan_reports("dwell_time"):
            scan_commands.append("get_dwell_time")
        if (
            "set_imsize" in self.commands or "imsize" not in self._parameters()
        ):  # else the size is fixed, and reported
            scan_commands.append("set_imsize")
            if not self._scan_reports("imsize"):
                scan_commands.append("get_imsize")
        self._offer("acquire.scan", scan_commands, self._scan, uses=["imsize", "dwell_time", "optics.fov"])
        self._offer(
            "acquire.spectrum",
            ["acquire_spectrum", "set_eds_exposure_time", "get_eds_exposure_time"],
            self._spectrum,
            uses=["eds_exposure_time"],
        )

    def _offer(
        self, role: str, needs: list[str], act: Callable[..., Values], uses: list[str] | None = None
    ) -> bool:
        """Offer role when the server has every command in needs, and units that can be converted for every setting in uses."""
        lacking = [command for command in needs if command not in self.commands]
        if lacking:
            self.missing[role] = f"the server has no {' or '.join(lacking)}"
            return False
        try:
            for name in uses or []:
                for command in (SETTINGS[name].set_tool, SETTINGS[name].get_tool):
                    if command in self.commands:
                        self._scales(name, command)
        except ScopeError as problem:
            self.missing[role] = str(problem)
            return False
        self.acts[role] = act
        return True

    def _drop_unimplemented(self) -> None:
        """Read each role once, and take away those whose tool exists but is not implemented for this microscope."""
        for role, read in list(self.reads.items()):
            try:
                read()
            except ScopeError as problem:
                if "not implement" in str(problem):
                    del self.acts[role], self.reads[role]
                    self.missing[role] = str(problem)

    # ---- settings and their units ----

    def _scales(self, name: str, command: str) -> list[float]:
        """The size in SI units of one unit of each value of a command. Refuses a unit of another quantity."""
        setting, tool = SETTINGS[name], self.commands[command]
        usual = list(setting.values.values())
        if not any(usual):  # a number without a unit
            return [1.0] * len(usual)
        told = self._told_units(command)
        if told is None and setting.unit_varies:
            told = self._unit_in_words(tool)
        units = usual if told is None else [told] * len(usual) if isinstance(told, str) else told
        known = len(units) == len(usual) and all(
            unit in UNITS and UNITS[unit][0] == UNITS[wanted][0] for unit, wanted in zip(units, usual)
        )
        if not known:
            raise ScopeError(
                f"{tool} works in {', '.join(dict.fromkeys(units))}, which cannot be turned into SI units"
            )
        return [UNITS[unit][1] for unit in units]

    def _told_units(self, command: str) -> str | list[str] | None:
        """The units the server publishes for a command: one for all its values, or one for each."""
        action = self.published.get(self.commands[command], {})
        if command.startswith("get_"):
            return (action.get("returns") or {}).get("units")
        return next((argument.get("units") for argument in action.get("args") or []), None)

    def _unit_in_words(self, tool: str) -> str:
        words = self.offered[tool].description or ""
        return "rad" if "radians" in words and "unitless" not in words else "an unknown unit"

    def _set_role(self, role: str, **values: float) -> Values:
        self._write_setting(role, [values[name] for name in SETTINGS[role].values])
        return {}

    def _write_setting(self, name: str, values: list[float]) -> None:
        command = SETTINGS[name].set_tool
        # a whole number, such as a size in pixels, must stay one
        scaled = [
            value if scale == 1 else value / scale
            for value, scale in zip(values, self._scales(name, command))
        ]
        self.command(command, scaled if len(SETTINGS[name].values) > 1 else scaled[0], acts=True)

    def _scan_reports(self, name: str) -> bool:
        """Whether get_parameters reports a scan setting under scan, as asyncroscopy does when SCAN has no getter."""
        return name in (self._parameters().get("scan") or {})

    def _read_setting(self, name: str) -> Values:
        setting = SETTINGS[name]
        if setting.get_tool == "get_parameters":
            return {value: self._reported(value) for value in setting.values}
        if setting.get_tool not in self.commands and self._scan_reports(name):
            (value,) = setting.values
            return {value: float(self._parameters()["scan"][name])}
        got = self.command(setting.get_tool)
        if got is None:
            raise ScopeError(
                f"{self.commands[setting.get_tool]} gave no value in this mode of the microscope"
            )
        numbers = got if isinstance(got, list) else [got]
        read = {
            value: one * scale
            for value, one, scale in zip(setting.values, numbers, self._scales(name, setting.get_tool))
        }
        return {**dict.fromkeys(setting.values), **read}  # an axis this stage does not have is None

    def _set_and_check(self, name: str, value: float) -> None:
        """Make a setting that has one value and read it back, so that nothing is acquired at another value."""
        self._write_setting(name, [value])
        got = next(iter(self._read_setting(name).values()))
        if not math.isclose(got, value, rel_tol=1e-3):
            what = SETTINGS[name].set_tool.removeprefix("set_")
            raise ScopeError(
                f"asked for {what} {value:g}, but the microscope reports {got:g}; nothing was acquired"
            )

    def _parameters(self) -> Values:
        """The server's get_parameters, or nothing when it has none or cannot answer in the microscope's present mode."""
        if "get_parameters" not in self.commands:
            return {}
        try:
            return self.command("get_parameters")
        except ScopeError:
            return {}

    def _reported(self, name: str) -> float:
        value = self._parameters().get(name)
        if value is None:
            raise ScopeError(f"get_parameters does not report {name} in the microscope's present mode")
        return float(value)

    # ---- actions ----

    def _move_stage(self, **axes: float | None) -> Values:
        """Move to the axes given. An axis of None stays where it is."""
        if all(value is None for value in axes.values()):
            return {}
        if "NaN on an axis leaves it" in (self.offered[self.commands["move_stage"]].description or ""):
            scales = self._scales("stage.move", "move_stage")
            position = [
                "NaN" if value is None else value / scale for value, scale in zip(axes.values(), scales)
            ]
            self.command("move_stage", position, acts=True)
            return {}
        here = self._read_setting("stage.move")
        position = [here[axis] if value is None else value for axis, value in axes.items()]
        while position[-1] is None:
            position.pop()
        self._write_setting("stage.move", position)
        return {}

    def _place_beam(self, x: float, y: float) -> Values:
        self.command("place_beam", [x, y], acts=True)
        return {}

    def _blank_beam(self, blanked: bool) -> Values:
        self.command("blank_beam" if blanked else "unblank_beam", acts=True)
        return {}

    def _scan(self, size: int, dwell_s: float, fov_m: float | None, detector: str | None) -> Values:
        self._set_scan_size(size)
        self._set_and_check("dwell_time", dwell_s)
        if "set_scan_region" in self.commands:  # without the tool nothing can have narrowed the region
            self.command("set_scan_region", [0.0, 0.0, 1.0, 1.0], acts=True)
        if fov_m is not None:
            self._set_and_check("optics.fov", fov_m)
        detectors = [detector] if detector else []
        key = self.command("acquire_scanned_image", detectors, acts=True, seconds=2 * size * size * dwell_s)
        image, facts = self.data.read(key)
        if image.shape != (size, size):
            raise ScopeError(
                f"asked for {size} x {size} pixels, but {key} has {' x '.join(map(str, image.shape))}"
            )
        if "pixel_size_m" in facts:
            pixel_m = self._fact(key, facts, "pixel_size_m")
        else:  # some servers keep only the field, and the scan is square
            pixel_m = self._read_setting("optics.fov")["fov_m"] / size
        return {"image": image, "pixel_m": pixel_m, "key": key}

    def _set_scan_size(self, size: int) -> None:
        if "set_imsize" in self.commands:
            self._set_and_check("imsize", size)
            return
        fixed = round(self._reported("imsize"))
        if size != fixed:
            raise ScopeError(
                f"this server scans {fixed} x {fixed} pixels and has no tool to change that; ask for size {fixed}"
            )

    def _photograph(self, size: int, exposure_s: float) -> Values:
        self.command("camera_set_imsize", int(size), acts=True)
        self.command("camera_set_exposure_time", float(exposure_s), acts=True)
        told = self._parameters().get("camera") or {}
        if told.get("imsize") != size or not math.isclose(
            float(told.get("exposure_time", math.nan)), exposure_s, rel_tol=1e-3
        ):
            raise ScopeError(
                f"asked the camera for {size} px and {exposure_s:g} s, but it reports {told.get('imsize')} px and "
                f"{told.get('exposure_time')} s; nothing was acquired"
            )
        key = self.command("acquire_camera_image", acts=True, seconds=2 * exposure_s + 5)
        image, facts = self.data.read(key)
        if image.shape != (size, size):
            raise ScopeError(
                f"asked for {size} x {size} pixels, but {key} has {' x '.join(map(str, image.shape))}"
            )
        if "pixel_size_m" not in facts:
            raise ScopeError(
                f"the camera image was saved as {key}, but it does not say its pixel_size_m; without it no "
                "distance in the image can be measured"
            )
        return {"image": image, "pixel_m": self._fact(key, facts, "pixel_size_m"), "key": key}

    def _spectrum(self, exposure_s: float, detector: str | None) -> Values:
        detector = (detector or "eds").lower()
        if detector != "eds":
            raise ScopeError(f"the server cannot set the exposure of the detector {detector}; use eds")
        self._set_and_check("eds_exposure_time", exposure_s)
        key = self.command("acquire_spectrum", detector, acts=True, seconds=2 * exposure_s)
        counts, facts = self.data.read(key)
        return {
            "counts": counts,
            "channel_ev": self._fact(key, facts, "energy_dispersion_ev"),
            "offset_ev": self._fact(key, facts, "energy_offset_ev"),
            "key": key,
        }

    @staticmethod
    def _fact(key: str, facts: dict[str, Any], name: str) -> float:
        if not isinstance(facts.get(name), (int, float)):
            raise ScopeError(f"the data was saved as {key}, but it does not say its {name}")
        return float(facts[name])
