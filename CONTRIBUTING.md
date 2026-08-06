# Contributing

Contributions should keep the zero-argument beginner workflows working and
preserve the causal, edge-deployable design.

## Development check

```bash
make setup
make check
```

Before opening a pull request:

- add a focused regression test for behavior changes;
- run the unit and synthetic checks;
- run ShellCheck after changing a benchmark script;
- do not commit input videos, generated outputs, environments, or raw results;
- report performance with the same input, profile, power mode, and frame count;
- keep desktop quality evaluation separate from Jetson systems measurement.

Bug reports should include the command, input resolution/codec, platform,
Python and OpenCV versions, selected profile, log output, and whether the Git
tree was modified.
