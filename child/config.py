"""Run configuration: YAML defaults with command-line overrides.

Every experiment is described by a small YAML file (``configs/*.yaml``) holding
the paper defaults; any value can be overridden on the command line, e.g.::

    python -m child.eval --config configs/child.yaml --in_dataset ISIC2019 --seed 0
"""

import argparse
import os
from datetime import datetime

import yaml

from child.data import NUM_CLASSES
from child.detectors import SCORE_CHOICES
from child.hitl.selection import SELECT_CHOICES


def build_parser():
    """Command-line interface of ``child.eval``."""
    parser = argparse.ArgumentParser(
        description="CHILD: human-in-the-loop OOD detection for clinical deployment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("--config", type=str, default=None,
                        help="YAML file with default values (CLI arguments take precedence)")

    # --- run setting -------------------------------------------------------
    parser.add_argument("--in_dataset", type=str, default="skin40",
                        choices=sorted(NUM_CLASSES), help="in-distribution benchmark")
    parser.add_argument("--root-dir", type=str, default="data", help="root dir of the datasets")
    parser.add_argument("--checkpoint-root", type=str, default="result/classification",
                        help="root dir of the trained ID classifiers")
    parser.add_argument("--cache-dir", type=str, default="cache",
                        help="dir with the pre-computed OODD features/scores")
    parser.add_argument("--output-dir", type=str, default="result/ood/run",
                        help="dir where logs, metrics and plots are written")
    parser.add_argument("--name", type=str, default="eval_ood", help="name of the result CSV")
    parser.add_argument("--info", type=str, default="", help="free-text experiment note")
    parser.add_argument("--timestamp", type=str, default="",
                        help="run timestamp (default: current time)")
    parser.add_argument("--seed", type=int, default=5, help="random seed")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index")
    parser.add_argument("-b", "--batch-size", type=int, default=64, help="mini-batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="data loader workers")

    # --- base detector -----------------------------------------------------
    parser.add_argument("--score", type=str, default="OODD", choices=SCORE_CHOICES,
                        help="base OOD detector")
    parser.add_argument("--react_threshold", type=float, default=98,
                        help="ReAct clipping percentile of the ID train activations")
    parser.add_argument("--logitGap_N_ratio", type=float, default=0.2,
                        help="LogitGap: ratio of classes used for the gap")
    parser.add_argument("--ash_percentile", type=float, default=95,
                        help="ASH-S pruning percentile")

    # --- CHILD -------------------------------------------------------------
    parser.add_argument("--use_humun", action="store_true", default=False,
                        help="enable CHILD (risk-aware selection + score calibration)")
    parser.add_argument("--feedback_ratio", type=float, default=0.05,
                        help="rho: fraction of the stream that may be reviewed")
    parser.add_argument("--quantile", type=float, default=1,
                        help="alpha: quantile level in %% defining the risk interval width")
    parser.add_argument("--select", type=str, default="risk", choices=SELECT_CHOICES,
                        help="feedback querying strategy")
    parser.add_argument("--alpha", type=float, default=0.08,
                        help="beta: calibration coefficient")
    parser.add_argument("--hard_assign_alpha", type=float, default=1.0,
                        help="strength of the hard-assignment term H_t")
    parser.add_argument("--skip_threshold", type=float, default=0.8,
                        help="eta: semantic confidence threshold gating the hard assignment")
    parser.add_argument("--filter_threshold", type=float, default=1.0,
                        help="redundancy control when filling the feedback caches")
    parser.add_argument("--K", type=int, default=1,
                        help="rank of the similarity used by the calibration (1 = maximum)")
    parser.add_argument("--cold_num", type=int, default=0,
                        help="number of samples observed before calibration starts")

    # --- evaluation --------------------------------------------------------
    parser.add_argument("--use_openood_metrics", action="store_true", default=False,
                        help="compute the metrics with OpenOOD's convention")
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True,
                        help="write the diagnostic plots")

    return parser


def _apply_yaml(parser, args):
    """Fill arguments that were not given on the command line from the YAML file."""
    if not args.config:
        return args
    with open(args.config) as handle:
        config = yaml.safe_load(handle) or {}

    cli_defaults = {action.dest: action.default for action in parser._actions}
    for key, value in config.items():
        if key not in cli_defaults:
            raise ValueError(f"Unknown configuration key '{key}' in {args.config}")
        if getattr(args, key) == cli_defaults[key]:  # not overridden on the CLI
            setattr(args, key, value)
    return args


def load_config(argv=None):
    """Parse the configuration and derive the run-specific fields."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args = _apply_yaml(parser, args)

    args.n_cls = NUM_CLASSES[args.in_dataset]
    if not args.timestamp:
        args.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.log_directory = os.path.join(args.output_dir, args.score, args.timestamp, args.in_dataset)
    os.makedirs(args.log_directory, exist_ok=True)
    return args
