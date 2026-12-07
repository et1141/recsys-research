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

# On lab hosts ($ZIOB set), keep uv's Python on /ziob, not on the 2 GB /home
lab_uv := 'env ${ZIOB:+UV_PYTHON_INSTALL_DIR="$ZIOB/.local/share/uv/python"} uv'

# Start a supervised extraction run in tmux from a run directory with run.json (lab host)
extract run_dir *args:
    {{ lab_uv }} run --no-project --python 3.12 python scripts/extract_run.py {{ quote(run_dir) }} {{ args }}

# Merge extraction run databases into the central feature store (stdlib only)
merge-features central +runs:
    {{ lab_uv }} run --no-project --python 3.12 python -c "import sys; sys.path.insert(0, 'src'); from recsysup.extraction.merge import main; sys.exit(main())" --into {{ quote(central) }} {{ runs }}
    rm -f {{ quote(central + ".inspect.json") }}

# Browse a feature store read-only in the browser (Datasette)
features-ui store:
    [ -f {{ quote(store + ".inspect.json") }} ] || uvx datasette inspect {{ quote(store) }} --inspect-file {{ quote(store + ".inspect.json") }}
    uvx datasette serve --immutable {{ quote(store) }} --inspect-file {{ quote(store + ".inspect.json") }} --setting sql_time_limit_ms 15000 --setting max_returned_rows 2000

# Run training from a TOML configuration: [--mode development|official] [--wandb disabled|offline|online]
train-config config *args:
    uv run recsysup train-config {{ quote(config) }} {{ args }}
