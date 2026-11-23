"""Search for and exactly verify a 12-term Waring decomposition of sigma_(4,5)."""

from __future__ import annotations

import argparse
import json
import math
import platform
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


N_VARIABLES = 5
DEGREE = 4
WIDTH = 12
ADAM_LR = 0.025
NEAR_EXACT_THRESHOLD = 1e-6


def multiindices(n_variables: int, degree: int) -> Iterator[tuple[int, ...]]:
    """Yield every exponent tuple of the given total degree."""
    if n_variables == 1:
        yield (degree,)
        return
    for exponent in range(degree + 1):
        for tail in multiindices(n_variables - 1, degree - exponent):
            yield (exponent, *tail)


ALPHAS = tuple(multiindices(N_VARIABLES, DEGREE))
MULTINOMIALS = tuple(
    math.factorial(DEGREE) // math.prod(math.factorial(exponent) for exponent in alpha)
    for alpha in ALPHAS
)
TARGET = tuple(int(max(alpha) == 1) for alpha in ALPHAS)


class WaringModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.raw_directions = torch.nn.Parameter(
            0.5 * torch.randn(WIDTH, N_VARIABLES, dtype=torch.float64)
        )
        self.weights = torch.nn.Parameter(0.5 * torch.randn(WIDTH, dtype=torch.float64))

    def directions(self) -> torch.Tensor:
        return F.normalize(self.raw_directions, dim=1, eps=1e-12)

    def coefficient_matrix(
        self, exponents: torch.Tensor, multinomials: torch.Tensor
    ) -> torch.Tensor:
        # Column s contains the monomial coefficients of the fourth power of L_s.
        powers = self.directions()[:, None, :] ** exponents[None, :, :]
        return (powers.prod(dim=2) * multinomials).T


def fit_trial(
    seed: int, steps: int, lbfgs_steps: int
) -> tuple[np.ndarray, np.ndarray, float, str]:
    torch.manual_seed(seed)
    model = WaringModel()
    exponents = torch.tensor(ALPHAS, dtype=torch.float64)
    multinomials = torch.tensor(MULTINOMIALS, dtype=torch.float64)
    target = torch.tensor(TARGET, dtype=torch.float64)
    target_norm_sq = target.square().sum()
    target_norm = math.sqrt(float(target_norm_sq))
    adam = torch.optim.Adam(model.parameters(), lr=ADAM_LR)

    def loss() -> torch.Tensor:
        # L = ||A lambda - c||^2 / ||c||^2, using all 70 quartic coefficients.
        matrix = model.coefficient_matrix(exponents, multinomials)
        return (matrix @ model.weights - target).square().sum() / target_norm_sq

    @torch.no_grad()
    def refit_weights() -> float:
        # With the linear forms fixed, minimizing L in lambda is linear least squares.
        matrix = model.coefficient_matrix(exponents, multinomials).numpy()
        weights = np.linalg.lstsq(matrix, target.numpy(), rcond=None)[0]
        model.weights.copy_(torch.from_numpy(weights))
        return float(np.linalg.norm(matrix @ weights - target.numpy()) / target_norm)

    best_residual = math.inf
    best_stage = ""
    best_state = None

    def checkpoint(residual: float, stage: str) -> None:
        nonlocal best_residual, best_stage, best_state
        if residual < best_residual:
            best_residual = residual
            best_stage = stage
            best_state = {name: value.clone() for name, value in model.state_dict().items()}

    # Adam updates both parameter blocks. The least-squares step then refits lambda.
    for step in range(1, steps + 1):
        adam.zero_grad()
        loss().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=20.0)
        adam.step()
        checkpoint(refit_weights(), f"adam:{step}")

    if best_state is None:
        raise RuntimeError(f"No finite checkpoint for seed {seed}.")
    model.load_state_dict(best_state)

    if lbfgs_steps > 0:
        # Refine the best Adam checkpoint jointly, then try one more least-squares fit.
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=0.5,
            max_iter=lbfgs_steps,
            tolerance_grad=1e-13,
            tolerance_change=1e-13,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            objective = loss()
            objective.backward()
            return objective

        lbfgs.step(closure)
        with torch.no_grad():
            checkpoint(math.sqrt(float(loss())), "lbfgs")
        checkpoint(refit_weights(), "lbfgs+least_squares")
        model.load_state_dict(best_state)

    with torch.no_grad():
        return (
            model.directions().numpy(),
            model.weights.detach().numpy(),
            math.sqrt(float(loss())),
            best_stage,
        )


def recover_exact_terms(
    directions: np.ndarray, weights: np.ndarray
) -> list[tuple[Fraction, tuple[int, ...]]] | None:
    """Round the candidate and return it only if all coefficients agree over Q."""
    terms = []
    for direction, weight in zip(directions, weights, strict=True):
        scale = min((abs(float(entry)) for entry in direction if abs(entry) > 1e-8), default=0.0)
        if scale == 0.0:
            return None
        form = tuple(round(float(entry) / scale) for entry in direction)
        norm_squared = sum(entry * entry for entry in form)
        # A unit-normalized form is divided by sqrt(norm_squared), so its fourth
        # power contributes a factor of 1 / norm_squared^2 to the raw weight.
        coefficient = Fraction(float(weight)).limit_denominator(6) / norm_squared**2
        if coefficient:
            terms.append((coefficient, form))

    for alpha, multinomial, expected in zip(ALPHAS, MULTINOMIALS, TARGET, strict=True):
        actual = sum(
            coefficient * multinomial * math.prod(base**power for base, power in zip(form, alpha))
            for coefficient, form in terms
        )
        if actual != expected:
            return None
    return terms


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    trials = parser.add_mutually_exclusive_group()
    trials.add_argument("--trials", type=int, default=20, help="number of random restarts")
    trials.add_argument("--trial-index", type=int, help="run only this zero-based restart index")
    parser.add_argument("--steps", type=int, default=2500, help="Adam steps per restart")
    parser.add_argument("--lbfgs-steps", type=int, default=200, help="L-BFGS iteration limit")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--seed", type=int, default=20260702, help="base seed")
    parser.add_argument("--output", type=Path, help="optional JSON results path")
    args = parser.parse_args()
    if min(args.trials, args.steps, args.threads) < 1 or args.lbfgs_steps < 0:
        parser.error("trials, steps, and threads must be positive; L-BFGS steps must be nonnegative")
    if args.trial_index is not None and args.trial_index < 0:
        parser.error("trial index must be nonnegative")

    torch.set_num_threads(args.threads)
    indices = range(args.trials) if args.trial_index is None else (args.trial_index,)
    results = []
    for index in indices:
        seed = args.seed + 10_000 * WIDTH + index
        directions, weights, residual, stage = fit_trial(seed, args.steps, args.lbfgs_steps)
        terms = recover_exact_terms(directions, weights)
        certificate = None
        if terms is not None:
            certificate = {
                "coefficients_verified": len(ALPHAS),
                "terms": [
                    {"coefficient": str(coefficient), "linear_form": list(form)}
                    for coefficient, form in terms
                ],
            }
        results.append({
            "trial_index": index,
            "seed": seed,
            "relative_residual": residual,
            "best_stage": stage,
            "near_exact": residual < NEAR_EXACT_THRESHOLD,
            "certificate": certificate,
        })
        print(f"Trial {index:02d} (seed {seed}): relative residual = {residual:.6e}", flush=True)
        if terms is not None:
            print(f"  Verified {len(ALPHAS)} coefficients exactly for {len(terms)} terms.")
            for coefficient, form in terms:
                print(f"  {str(coefficient):>6}  {form}")

    near_count = sum(result["near_exact"] for result in results)
    exact_count = sum(result["certificate"] is not None for result in results)
    print(f"Near-exact restarts (< {NEAR_EXACT_THRESHOLD:g}): {near_count}/{len(results)}")
    print(f"Exactly verified restarts: {exact_count}/{len(results)}")
    if args.output is not None:
        report = {
            "target": "sigma_4_5",
            "width": WIDTH,
            "base_seed": args.seed,
            "adam_steps": args.steps,
            "adam_learning_rate": ADAM_LR,
            "lbfgs_max_iter": args.lbfgs_steps,
            "threads": args.threads,
            "near_exact_threshold": NEAR_EXACT_THRESHOLD,
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "platform": platform.platform(),
                "device": "cpu",
                "dtype": "float64",
            },
            "trials": results,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if exact_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
