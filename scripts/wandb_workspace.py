"""Preview or create a new W&B workspace view for recommender runs."""

import argparse
import json
import re
from urllib.parse import urlsplit

COHORT_FIELDS = {
    "dataset_id": "dataset_id",
    "dataset_version": "dataset_version",
    "data_identity": "data_identity_sha256",
    "protocol_id": "protocol_id",
    "protocol_version": "protocol_version",
}
PINNED_COLUMNS = [
    "run:displayName",
    "run:state",
    "config:method",
    "config:variant",
    "config:seed",
    "config:attempt",
    "config:experiment_id",
    "config:run_class",
    *(f"config:{field}" for field in COHORT_FIELDS.values()),
    "summary:review_status",
]


def nonblank(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("expected a nonblank value")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", required=True, type=nonblank)
    parser.add_argument("--project", default="recsysup", type=nonblank)
    parser.add_argument(
        "--view", choices=["diagnostics", "development", "official"], required=True
    )
    parser.add_argument("--name", type=nonblank)
    parser.add_argument("--metric", action="append", required=True, type=nonblank)
    parser.add_argument("--history-metric", action="append", type=nonblank, default=[])
    for field in COHORT_FIELDS:
        parser.add_argument(f"--{field.replace('_', '-')}", type=nonblank)
    parser.add_argument(
        "--publish", action="store_true", help="Create and verify a new saved view."
    )
    args = parser.parse_args()

    cohort_flags = [f"--{field.replace('_', '-')}" for field in COHORT_FIELDS]
    if args.view == "diagnostics":
        if any(getattr(args, field) is not None for field in COHORT_FIELDS):
            parser.error("diagnostics displays all cohorts; omit the cohort arguments")
    else:
        missing = [
            flag
            for field, flag in zip(COHORT_FIELDS, cohort_flags, strict=True)
            if getattr(args, field) is None
        ]
        if missing:
            parser.error(f"--view {args.view} requires {', '.join(missing)}")
        if not re.fullmatch(r"[0-9a-f]{64}", args.data_identity):
            parser.error("--data-identity must be a lowercase SHA-256 digest")
    return args


def workspace_plan(args: argparse.Namespace) -> dict:
    filters = {}
    if args.view != "diagnostics":
        filters = {
            "state": "finished",
            "config": {
                "tracking_schema_version": 1,
                "run_class": args.view,
                **{key: getattr(args, arg) for arg, key in COHORT_FIELDS.items()},
            },
            "exclude_tags": ["invalid", "superseded"],
        }
        if args.view == "official":
            filters["summary"] = {"review_status": "accepted"}
            filters["exclude_tags"].append("smoke")

    metrics = list(dict.fromkeys(args.metric))
    return {
        "entity": args.entity,
        "project": args.project,
        "name": args.name or f"RecsysUP {args.view}",
        "filters": filters,
        "pinned_columns": [*PINNED_COLUMNS, *(f"summary:{key}" for key in metrics)],
        "groupby": [],
        "summary_metrics": metrics,
        "history_metrics": list(dict.fromkeys(args.history_metric)),
    }


def build_workspace(plan: dict):
    # The optional publishing SDK is available in the documented uv environment.
    from wandb_workspaces import workspaces as ws
    from wandb_workspaces.reports import v2 as wr

    filters = plan["filters"]
    conditions = []
    if filters:
        conditions = [
            ws.Metric("State") == filters["state"],
            *(ws.Config(key) == value for key, value in filters["config"].items()),
            *(
                ws.Summary(key) == value
                for key, value in filters.get("summary", {}).items()
            ),
            ws.Tags().notin(filters["exclude_tags"]),
        ]
    sections = [
        ws.Section(
            name="Run results",
            is_open=True,
            panels=[
                *(
                    wr.BarPlot(title=key, metrics=[key])
                    for key in plan["summary_metrics"]
                ),
                wr.RunComparer(),
            ],
        ),
    ]
    if plan["history_metrics"]:
        sections.append(
            ws.Section(
                name="Run history",
                is_open=True,
                panels=[
                    wr.LinePlot(title=key, x="Step", y=[key])
                    for key in plan["history_metrics"]
                ],
            )
        )
    return ws.Workspace(
        entity=plan["entity"],
        project=plan["project"],
        name=plan["name"],
        sections=sections,
        runset_settings=ws.RunsetSettings(
            filters=ws.And(*conditions) if conditions else "",
            pinned_columns=plan["pinned_columns"],
            groupby=plan["groupby"],
        ),
        auto_generate_panels=False,
    )


def metric_name(metric):
    return getattr(metric, "name", metric)


def view_signature(workspace) -> tuple:
    # The SDK exposes filter expressions as strings on read-back. Compare the
    # serialized runset filters to preserve distinctions such as tag membership.
    filters = workspace._spec["spec"]["section"]["runSets"][0]["filters"]
    sections = [
        (
            section.name,
            [
                (
                    type(panel).__name__,
                    getattr(panel, "title", None),
                    [metric_name(key) for key in getattr(panel, "metrics", [])],
                    metric_name(getattr(panel, "x", None)),
                    [metric_name(key) for key in getattr(panel, "y", [])],
                )
                for panel in section.panels
            ],
        )
        for section in workspace.sections
    ]
    return (
        workspace.entity,
        workspace.project,
        workspace.name,
        filters,
        workspace.runset_settings.pinned_columns,
        workspace.runset_settings.groupby,
        sections,
    )


def normalize_workspace_url(url: str) -> str:
    # The SDK joins the entity and project with os.path.join.
    parts = urlsplit(url)
    return parts._replace(path=parts.path.replace("\\", "/")).geturl()


def browser_workspace_url(url: str) -> str:
    parts = urlsplit(normalize_workspace_url(url))
    if parts.netloc not in {"forge.coreweave.com", "wandb.ai"}:
        return parts.geturl()

    # The SDK omits Forge's /wandb mount. W&B's canonical route redirects
    # to the mounted workspace and preserves the saved view query.
    segments = parts.path.strip("/").split("/")
    if (
        parts.netloc == "forge.coreweave.com"
        and len(segments) >= 3
        and segments[0] == "wandb"
    ):
        segments = segments[1:]
    if len(segments) == 2:
        segments.append("workspace")
    path = "/" + "/".join(segments)
    return parts._replace(scheme="https", netloc="wandb.ai", path=path).geturl()


def main() -> None:
    args = parse_args()
    plan = workspace_plan(args)
    if not args.publish:
        print(json.dumps(plan, indent=2))
        return

    try:
        workspace = build_workspace(plan)
    except ModuleNotFoundError as error:
        raise SystemExit(
            "Install wandb-workspaces==0.4.13 to publish this view."
        ) from error

    expected = view_signature(workspace)
    workspace.save()
    sdk_url = normalize_workspace_url(workspace.url)
    print(browser_workspace_url(sdk_url), flush=True)
    published = type(workspace).from_url(sdk_url)
    if view_signature(published) != expected:
        raise SystemExit("Saved workspace settings differ from the requested settings.")


if __name__ == "__main__":
    main()
