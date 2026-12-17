"""The microscope roles on an asyncroscopy MCP server.

SETTINGS says which tools set and read each role, because the server does not name our roles. The units the server
publishes in its tool action_space win over the units in SETTINGS.
"""

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable
from urllib.parse import urlsplit

from fastmcp import FastMCP

from ..core.roles import ScopeError, roles
from ..core.scope import Backend, Scope, Values
from ..settings import is_loopback
from .call_mcp_server import Link, shown
from .tiled_data import TiledData


@dataclass(frozen=True)
class Setting:
    """One thing to set and read back: its two tools, and its values in the order the tools take them, each with its usual unit."""

    set_tool: str
    get_tool: str
    values: dict[str, str]
    unit_varies: bool = False


SETTINGS = {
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
    "imsize": Setting("set_imsize", "get_imsize", {"size": "px"}),
    "dwell_time": Setting("set_dwell_time", "get_dwell_time", {"dwell_s": "s"}),
    "eds_exposure_time": Setting("set_eds_exposure_time", "get_eds_exposure_time", {"exposure_s": "s"}),
}
SHARED_COMMANDS = {
    "set_imsize",
    "get_imsize",
    "set_dwell_time",
    "get_dwell_time",
    "set_scan_region",
    "set_eds_exposure_time",
    "get_eds_exposure_time",
    "set_exposure_time",
}
CAMERA_COMMANDS = ("set_imsize", "set_exposure_time")
OTHER_COMMANDS = {
    "place_beam",
    "blank_beam",
    "unblank_beam",
    "acquire_scanned_image",
    "acquire_spectrum",
    "acquire_camera_image",
    "acquire_diffraction_image",
    "set_optical_mode",
}
STEM_ROLES = {"acquire.scan", "optics.fov", "beam.place", "acquire.spectrum", "acquire.diffraction"}
TEM_ROLES = {"acquire.image", "optics.focus", "optics.magnification", "optics.beam_tilt", "optics.intensity"}
COMMANDS = (
    SHARED_COMMANDS
    | OTHER_COMMANDS
    | {tool for one in SETTINGS.values() for tool in (one.set_tool, one.get_tool)}
)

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

    def __init__(
        self,
        link: Link | str | FastMCP,
        device: str | None = None,
        timeout: float = 60.0,
        scan_size: int | None = None,
        tiled: str | None = None,
    ) -> None:
        """Connect to the server, or use link when it is already open, and find the roles it can do."""
        super().__init__()
        self.owned = not isinstance(link, Link)
        self.link = Link(link, timeout=timeout) if self.owned else link
        self.url, self.device, self.tiled = self.link.url, device, tiled
        self.address = shown(str(self.url))
        self.local = is_loopback(urlsplit(str(self.url)).hostname)
        self.simulated: bool | None = self.link.about.get("simulated")
        self.acts: dict[str, Callable[..., Values]] = {}
        self.reads: dict[str, Callable[[], Values]] = {}
        self.missing: dict[str, str] = {}
        self.scan_size = scan_size
        self.seen_size: int | None = None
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

    def close(self) -> None:
        """Close the link when this scope opened it."""
        if self.owned:
            self.link.close()

    def available(self) -> set[str]:
        """The roles this microscope can do."""
        return set(self.acts)

    @property
    def unreadable(self) -> set[str]:
        """The roles that can be set but not read back."""
        return {role for role in self.acts if roles[role].can_read} - set(self.reads)

    def info(self) -> Values:
        """What a run record keeps about this microscope."""
        return {
            **super().info(),
            "url": str(self.url),
            "device": self.device,
            "instrument_type": self.kinds.get(self.device or "") or None,
            "simulated": self.simulated,
            "unreadable": sorted(self.unreadable),
            "missing": dict(sorted(self.missing.items())),
            "scan_size": self.scan_size,
        }

    def begin(self, run_id: str, what: str, tools: Any = ()) -> None:
        """Take the server's turn for a run, when this scope opened the link."""
        if self.owned:
            self.link.take_turn(run_id, f"workflow {what}", self.stop_flag)

    def finish(self) -> None:
        """End the run and give the turn back."""
        try:
            super().finish()
        finally:
            if self.owned:
                self.link.give_turn()

    def _do(self, role: str, args: Values) -> Values:
        """Do one role, in the optical mode it belongs to."""
        self._enter_for(role)
        return self.acts[role](**args)

    def _get(self, role: str) -> Values:
        """Read one role, in the optical mode it belongs to. Raises ScopeError when the server cannot read it."""
        if role not in self.reads:
            raise ScopeError(f"this server can set {role} but has no tool that reads it")
        self._enter_for(role)
        return self.reads[role]()

    def _enter_for(self, role: str) -> None:
        """Change to STEM for a scan role and to TEM for a camera or TEM optics role, when set_optical_mode exists."""
        if "set_optical_mode" not in self.commands:
            return
        if role in STEM_ROLES:
            self.enter("stem")
        elif role in TEM_ROLES:
            self.enter("tem")

    def mode(self) -> str:
        """The optical mode, tem or stem, or nothing when the server has no tool to change it."""
        if "set_optical_mode" not in self.commands:
            return ""
        return "stem" if str(self._parameters().get("optical_mode")).lower() == "stem" else "tem"

    def _change_mode(self, mode: str) -> None:
        """Switch to the optical mode tem or stem, and check that the microscope reports it."""
        self.command("set_optical_mode", mode.upper(), acts=True)
        if self.mode() != mode:
            raise ScopeError(f"asked for {mode.upper()} mode, but the microscope reports {self.mode().upper()}")

    def _light(self) -> Values:
        """Nothing: the microscope keeps the spot size and intensity of each optical mode itself."""
        return {}

    def _set_light(self, light: Values) -> None:
        """Nothing to set back: the microscope keeps each mode's own spot size and intensity."""

    @property
    def offered(self) -> dict[str, Any]:
        """The tools of the server, by name."""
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
        return self._call_in_order(self.commands[command], *values, acts=acts, seconds=seconds)

    def _call_in_order(self, tool: str, *values: Any, acts: bool = False, seconds: float = 0.0) -> Any:
        """Call a tool with values in the order of its inputs."""
        names = self.offered[tool].input_schema.get("properties") or {}
        return self.call(tool, dict(zip(names, values)), acts, seconds)

    def _find_published(self) -> dict[str, dict[str, Any]]:
        """What the server publishes about each tool, with its units. Empty for a server without action_space."""
        if "action_space" not in self.offered:
            return {}
        return {action["tool"]: action for action in self.call("action_space")["actions"]}

    def _origins(self, tool: str) -> list[tuple[str, str]]:
        """The command and device of a tool. asyncroscopy says both in the tool's metadata; else the tool's name holds
        them, as in DigitalTwin_set_defocus. The metadata also gives the device's class and the microscopes using it."""
        told = (getattr(self.offered[tool], "meta", None) or {}).get("asyncroscopy")
        if isinstance(told, dict) and told.get("command") and told.get("device"):
            device = str(told["device"])
            self.classes[device] = str(told.get("device_class") or device)
            self.users[device] = {str(user) for user in told.get("used_by") or ()}
            self.kinds[device] = str(told.get("instrument_type") or "")
            return [(told["command"], device)] if told["command"] in COMMANDS else []
        return [
            (command, tool.removesuffix(f"_{command}"))
            for command in COMMANDS
            if tool.endswith(f"_{command}")
        ]

    def _find_commands(self) -> dict[str, str]:
        """The tool for each command on the microscope, and on the devices beside it, such as the scan."""
        self.classes: dict[str, str] = {}
        self.users: dict[str, set[str]] = {}
        self.kinds: dict[str, str] = {}
        found: dict[str, dict[str, str]] = {}
        for tool in self.offered:
            if self.published.get(tool, {}).get("unsupported"):
                continue
            for command, device in self._origins(tool):
                found.setdefault(command, {})[device] = tool
        self.device = self._choose_device(found)
        commands = {}
        for command, tools in found.items():
            if self.device in tools:
                commands[command] = tools[self.device]
            elif command in SHARED_COMMANDS:
                beside = self._beside(tools, "scan" if command == "set_imsize" else "")
                if beside:
                    commands[command] = beside
        self.camera = {
            command: tool
            for command in CAMERA_COMMANDS
            if (tool := self._beside(found.get(command, {}), "camera"))
        }
        return commands

    def _beside(self, tools: dict[str, str], kind: str) -> str | None:
        """The tool of the one device beside the microscope that has it, of a kind such as scan when one is named.
        When the server says which microscopes use each device, only this microscope's devices count."""
        of_kind = {
            device: tool
            for device, tool in tools.items()
            if self.classes.get(device, device).lower().endswith(kind)
        }
        used = {device: tool for device, tool in of_kind.items() if self.device in self.users.get(device, ())}
        left = list((used or of_kind).values())
        return left[0] if len(left) == 1 else None

    def _choose_device(self, found: dict[str, dict[str, str]]) -> str | None:
        """The device that is the microscope: the one asked for, by name or class, or the only one with a command
        that acts. When several act, the only one whose instrument_type is TEM or STEM is chosen."""
        acting = [
            command for command in found if command not in SHARED_COMMANDS and not command.startswith("get_")
        ]
        devices = sorted({device for command in acting for device in found[command]})
        electron = [device for device in devices if self.kinds.get(device, "").upper() in ("TEM", "STEM")]
        if self.device is None and len(electron) == 1:
            return electron[0]
        if self.device is None and len(devices) > 1:
            raise ScopeError(
                f"more than one device here could be the microscope: {', '.join(devices)}; choose one with device="
            )
        if self.device is None:
            return next(iter(devices), None)
        named = [
            device
            for device in devices
            if self.device.lower() in (device.lower(), self.classes.get(device, "").lower())
        ]
        if len(named) != 1:
            why = "more than one" if named else "no"
            raise ScopeError(
                f"this server has {why} microscope called {self.device}; it has {', '.join(devices) or 'none'}"
            )
        return named[0]

    def _find_data(self, timeout: float) -> TiledData | None:
        """The Tiled store where the server saves data: the address given, else the server's own, else None."""
        address = self.tiled or (self.link.about.get("urls") or {}).get("tiled")
        if not address and "DATA_get_config" in self.offered:
            address = self.call("DATA_get_config").get("uri")
        return TiledData(address, timeout) if address else None

    def map_roles(self) -> None:
        """Fill acts, reads and missing from the commands that the server has."""
        self._map_settings()
        self._map_beam()
        self._drop_unimplemented()
        self._map_acquisitions()

    def _map_settings(self) -> None:
        """Offer each setting role that the server can set, and read it when it can."""
        for role, setting in SETTINGS.items():
            if role not in roles:
                continue
            if role == "stage.move":
                offered = self._offer(role, ["move_stage", "get_stage"], self._move_stage, uses=[role])
            else:
                offered = self._offer(role, [setting.set_tool], partial(self._set_role, role), uses=[role])
            if offered and setting.get_tool in self.commands:
                self.reads[role] = partial(self._read_setting, role)

    def _map_beam(self) -> None:
        """Offer beam.place and beam.blank, and read them when get_parameters reports them."""
        reported = self._parameters()
        if self._offer("beam.place", ["place_beam"], self._place_beam) and "beam_position" in reported:
            self.reads["beam.place"] = lambda: dict(
                zip(("x", "y"), self.command("get_parameters")["beam_position"])
            )
        blanker = next((name for name in ("beam_blanked", "beam_blanker") if name in reported), None)
        if self._offer("beam.blank", ["blank_beam", "unblank_beam"], self._blank_beam) and blanker:
            self.reads["beam.blank"] = lambda: {"blanked": bool(self.command("get_parameters")[blanker])}

    def _map_acquisitions(self) -> None:
        """Offer the scan, the spectrum and the camera image. Diffraction stays missing: no tool sets the camera length."""
        self.missing["acquire.diffraction"] = (
            "the server has no tool that sets the camera length"
            if "acquire_diffraction_image" in self.commands
            else "the server has no acquire_diffraction_image"
        )
        if "acquire_camera_image" not in self.commands:
            self.missing["acquire.image"] = "the server has no acquire_camera_image"
        elif len(self.camera) < len(CAMERA_COMMANDS):
            self.missing["acquire.image"] = "the server has no tool that sets the camera's size and exposure"
        elif not isinstance(self._parameters().get("camera"), dict):
            self.missing["acquire.image"] = (
                "get_parameters does not report the camera's size and exposure, so they cannot be checked"
            )
        elif self.data:
            self.acts["acquire.image"] = self._photograph
        if not self.data:
            for role in ("acquire.scan", "acquire.spectrum", "acquire.image"):
                self.missing[role] = (
                    "the server gives a preview picture and no address to read the counts from"
                )
            return
        scan_commands = ["acquire_scanned_image", "set_dwell_time", "get_dwell_time", "set_fov", "get_fov"]
        if "set_imsize" in self.commands and self._reported_size() is None:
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

    def _scales(self, name: str, command: str) -> list[float]:
        """The size in SI units of one unit of each value of a command. Refuses a unit of another quantity."""
        setting, tool = SETTINGS[name], self.commands[command]
        usual = list(setting.values.values())
        if not any(usual):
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
        """The unit that a tool's description names, for a tool that publishes none."""
        words = self.offered[tool].description or ""
        return "rad" if "radians" in words and "unitless" not in words else "an unknown unit"

    def _set_role(self, role: str, **values: float) -> Values:
        """Set a setting role from its values by name."""
        self._write_setting(role, [values[name] for name in SETTINGS[role].values])
        return {}

    def _write_setting(self, name: str, values: list[float]) -> None:
        """Write a setting, with its values turned from SI into the server's units."""
        command = SETTINGS[name].set_tool
        scaled = [
            value if scale == 1 else value / scale
            for value, scale in zip(values, self._scales(name, command))
        ]
        self.command(command, scaled if len(SETTINGS[name].values) > 1 else scaled[0], acts=True)

    def _read_setting(self, name: str) -> Values:
        """Read a setting in SI units. A value the server leaves out is None."""
        setting = SETTINGS[name]
        if setting.get_tool == "get_parameters":
            return {value: self._reported(value) for value in setting.values}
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
        return {**dict.fromkeys(setting.values), **read}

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

    def _reported_size(self) -> float | None:
        """The scan size in get_parameters, on its own or with the other scan settings."""
        reported = self._parameters()
        scan = reported.get("scan")
        return reported.get("imsize", scan.get("imsize") if isinstance(scan, dict) else None)

    def _reported(self, name: str) -> float:
        """One number from get_parameters. Raises ScopeError when it is missing."""
        value = self._parameters().get(name)
        if value is None:
            raise ScopeError(f"get_parameters does not report {name} in the microscope's present mode")
        return float(value)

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
        """Put the beam at x, y."""
        self.command("place_beam", [x, y], acts=True)
        return {}

    def _blank_beam(self, blanked: bool) -> Values:
        """Blank or unblank the beam."""
        self.command("blank_beam" if blanked else "unblank_beam", acts=True)
        return {}

    def _scan(self, size: int, dwell_s: float, fov_m: float | None, detector: str | None) -> Values:
        """Acquire one scanned image at the size, dwell time and field asked for."""
        size = self._set_scan_size(size)
        self._set_and_check("dwell_time", dwell_s)
        if "set_scan_region" in self.commands:
            self.command("set_scan_region", [0.0, 0.0, 1.0, 1.0], acts=True)
        if fov_m is not None:
            self._set_and_check("optics.fov", fov_m)
        detectors = [detector] if detector else []
        key = self.command("acquire_scanned_image", detectors, acts=True, seconds=2 * size * size * dwell_s)
        image, facts = self.data.read(key)
        self.seen_size = image.shape[0]
        if image.shape != (size, size):
            raise ScopeError(
                f"asked for {size} x {size} pixels, but {key} has {' x '.join(map(str, image.shape))}"
            )
        if "pixel_size_m" in facts:
            pixel_m = self._fact(key, facts, "pixel_size_m")
        else:
            pixel_m = self._read_setting("optics.fov")["fov_m"] / size
        return {"image": image, "pixel_m": pixel_m, "key": key}

    def _set_scan_size(self, size: int) -> int:
        """Set the scan size. Returns the size the scan will have, which may be the config's scan_size."""
        if "get_imsize" in self.commands and "set_imsize" in self.commands:
            self._set_and_check("imsize", size)
            return size
        if "set_imsize" in self.commands:
            self._write_setting("imsize", [size])
        reported = self._reported_size() or self.scan_size or self.seen_size
        if reported is None:
            return size
        fixed = round(reported)
        if fixed == self.scan_size and "set_imsize" not in self.commands:
            return fixed
        if size != fixed and "set_imsize" in self.commands:
            raise ScopeError(
                f"asked for imsize {size}, but the microscope reports {fixed}; nothing was acquired"
            )
        if size != fixed:
            raise ScopeError(
                f"this server scans {fixed} x {fixed} pixels and has no tool to change that; ask for size {fixed}"
            )
        return fixed

    def _photograph(self, size: int, exposure_s: float) -> Values:
        """Take a camera image. The camera device keeps the size and exposure; acquire_camera_image takes none."""
        self._call_in_order(self.camera["set_imsize"], size, acts=True)
        self._call_in_order(self.camera["set_exposure_time"], exposure_s, acts=True)
        camera = self._parameters().get("camera") or {}
        try:
            matches = camera["imsize"] == size and math.isclose(
                camera["exposure_time"], exposure_s, rel_tol=1e-3
            )
        except (KeyError, TypeError):
            matches = False
        if not matches:
            raise ScopeError(
                f"asked the camera for {size} px and {exposure_s:g} s, but get_parameters reports {camera}; "
                "nothing was acquired"
            )
        key = self.command("acquire_camera_image", acts=True, seconds=2 * exposure_s)
        image, facts = self.data.read(key)
        if image.shape[:2] != (size, size):
            raise ScopeError(
                f"asked for {size} x {size} pixels, but {key} has {' x '.join(map(str, image.shape))}"
            )
        if "pixel_size_m" not in facts:
            raise ScopeError(
                f"the camera image {key} does not say its pixel_size_m; its metadata holds {', '.join(sorted(facts))}"
            )
        return {"image": image, "pixel_m": self._fact(key, facts, "pixel_size_m"), "key": key}

    def _spectrum(self, exposure_s: float, detector: str | None) -> Values:
        """Acquire one EDS spectrum."""
        detector = (detector or "eds").lower()
        if detector != "eds":
            raise ScopeError(f"the server cannot set the exposure of the detector {detector}; use eds")
        self._set_and_check("eds_exposure_time", exposure_s)
        key = self.command("acquire_spectrum", detector, acts=True, seconds=2 * exposure_s)
        counts, facts = self.data.read(key)
        return {
            "counts": counts,
            "channel_ev": self._fact(
                key,
                facts,
                "energy_dispersion_ev",
                ("dispersion", "dispersion_units", "eV/channel"),
                "Dispersion",
            ),
            "offset_ev": self._fact(
                key,
                facts,
                "energy_offset_ev",
                ("start_energy", "energy_units", "eV"),
                ("offset", "energy_units", "eV"),
                "OffsetEnergy",
            ),
            "key": key,
        }

    @staticmethod
    def _fact(key: str, facts: dict[str, Any], first: str, *names: str | tuple[str, str, str]) -> float:
        """The first of the names that facts hold as a number. A name given as (name, units key, unit) counts only
        when facts give that unit under the units key."""
        for name in (first, *names):
            if isinstance(name, tuple):
                name, units, unit = name
                if facts.get(units) != unit:
                    continue
            try:
                return float(facts[name])
            except (KeyError, TypeError, ValueError):
                continue
        raise ScopeError(f"the data was saved as {key}, but it does not say its {first}")
