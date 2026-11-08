set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# List available commands
default:
    @just --list

# Install the pinned Python, locked dependencies, and the pre-commit hook
setup:
    uv sync --locked
    uv run pre-commit install

# Check the lock file, formatting, lint rules, and types
check:
    uv lock --check
    uv run ruff format --check
    uv run ruff check
    uv run pyright

# Format code and apply safe lint fixes
format:
    uv run ruff format
    uv run ruff check --fix

# Run the test suite
test *args:
    uv run pytest {{ args }}

# Run training from a TOML configuration: [--mode development|official] [--wandb disabled|offline|online]
train-config config *args:
    uv run recsysup train-config {{ quote(config) }} {{ args }}
