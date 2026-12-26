"""Query-based and transfer-based black-box adversarial attacks in NumPy.

The package contains a small victim classifier with a query-counting oracle,
score-based attacks (NES, SimBA, Square), decision-based attacks (Boundary,
HopSkipJump), surrogate transfer attacks and two query-time defences.
"""

from .decision import boundary_attack, hopskipjump
from .defences import RandomisedInputOracle, StatefulDetector, StatefulOracle
from .evaluate import AttackSummary, evaluate_attack, select_correct
from .models import MLP, make_dataset
from .oracle import AttackResult, Oracle, QueryBudgetExceeded
from .score import dct_basis, nes_attack, simba_attack, square_attack
from .transfer import mi_fgsm, train_substitute

__all__ = [
    "MLP", "make_dataset", "Oracle", "AttackResult", "QueryBudgetExceeded",
    "nes_attack", "simba_attack", "square_attack", "dct_basis",
    "boundary_attack", "hopskipjump", "mi_fgsm", "train_substitute",
    "RandomisedInputOracle", "StatefulDetector", "StatefulOracle",
    "AttackSummary", "evaluate_attack", "select_correct",
]
