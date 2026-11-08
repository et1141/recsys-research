"""Create the named Modal W&B secret from allowed local dotenv keys only."""

import sys
from pathlib import Path

import modal
from dotenv import dotenv_values


def main():
    path = Path(__file__).resolve().parents[1] / ".env"
    values = dotenv_values(path, interpolate=False)
    allowed = ("WANDB_API_KEY", "WANDB_ENTITY", "WANDB_BASE_URL")
    contents = {key: str(values[key]).strip() for key in allowed if values.get(key)}
    if not contents.get("WANDB_API_KEY"):
        raise ValueError(".env must contain a nonempty WANDB_API_KEY")
    modal.Secret.objects.create("recsysup-wandb", contents)
    print("Created Modal secret recsysup-wandb (values hidden).")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - redact all third-party error payloads
        # Never include exception payloads that could contain secret values.
        print(
            f"Secret setup failed ({type(error).__name__}); no values displayed.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
