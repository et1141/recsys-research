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

# One exploration run: just train --method mf --dataset instruments-2018-l2o-v1 [...]
train *args:
    uv run recsysup train {{ args }}

# Experiment commands: just exp plan|run|status|select <spec> [...]
exp *args:
    uv run recsysup exp {{ args }}
