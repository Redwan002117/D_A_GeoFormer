"""Verify all dashboard-controlled pieces are in place."""
from geoformer.cli import build_parser
from geoformer.worker import app as worker_app, QUEUE
from dashboard.dashboard_server import app as dashboard_app
from model_phase2 import build_dual_axis_geoformer
from pipeline.phase1 import SpaceNet8Phase1Dataset, make_phase1_loaders

p = build_parser()
subparsers_actions = [a for a in p._actions if a.__class__.__name__ == '_SubParsersAction']
subcommands = sorted(subparsers_actions[0].choices.keys())
print("CLI subcommands:", subcommands)
print("worker subcommand:", "worker" in subcommands)

print("\nWorker endpoints (POST):")
worker_paths = [
    r.path for r in worker_app.routes
    if hasattr(r, "path") and hasattr(r, "methods") and "POST" in r.methods
]
for path in sorted(worker_paths):
    print(f"  POST {path}")

print("\nDashboard endpoints:")
dash_paths = [
    r.path for r in dashboard_app.routes
    if hasattr(r, "path")
]
for path in sorted(dash_paths):
    print(f"  {path}")

print("\nAll modules import OK - system ready!")
