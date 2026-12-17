## When to use
First, on a new connection to a microscope: it only reads, so it is safe on a real instrument. Compare its values with the microscope's own user interface, and between two backends (AutoScript directly and an MCP server).

## How it works
One `read` node per role, in a row. Nothing is set.

## Pitfalls
- A backend without one of these roles stops the run with an error that names the role. That is itself the answer: the role is missing there.
- Units are the library's: metres, radians, and C2 intensity from 0 to 1. The microscope's interface may show µm, mrad or percent.

## Verification
Each value should match the microscope's interface to its display precision.
