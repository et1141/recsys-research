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

# Merge extraction run databases into the central feature store (stdlib only)
merge-features central +runs:
    uv run --no-project --python 3.12 python -c "import sys; sys.path.insert(0, 'src'); from recsysup.extraction.merge import main; sys.exit(main())" --into {{ quote(central) }} {{ runs }}

# Browse a feature store read-only in the browser (Datasette)
features-ui store:
    uvx datasette serve --immutable {{ quote(store) }} --setting sql_time_limit_ms 15000 --setting max_returned_rows 2000

# Run training from a TOML configuration: [--mode development|official] [--wandb disabled|offline|online]
train-config config *args:
    uv run recsysup train-config {{ quote(config) }} {{ args }}
