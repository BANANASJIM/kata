# Security

## Reporting a vulnerability

Please do not open a public issue. Use **Report a vulnerability** on the [Security tab](https://github.com/BANANASJIM/kata/security) of this repository, which opens a private conversation with the maintainers. Say what you ran, what happened and which commit you used. A small file that reproduces it helps.

Kata has no releases yet, so only the latest commit on `main` gets fixes.

## Recipes and libraries can run code

A Kata `Library` can hold algorithms, which are Python files, and evaluating a recipe runs them with your permissions. Kata does not sandbox them. Treat a library or a `.kata` folder from someone else like a script from someone else: read the code in it before you open it.

Running code from a library you chose to open is how Kata works and not a vulnerability. Code that runs from a plain model or image file, or that is not the code whose checksum the recipe recorded, is one. Please report it.
