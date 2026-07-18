"""Custom PyKEEN models for the baseline suite (registered on import).

Only ``CPN3`` for now: Canonical Polyadic with N3 (nuclear-3-norm / Lp p=3)
regularization, per Lacroix et al. 2018 (``arXiv:1806.07297``). This is the exact
pure-embedding scorer (``phi_CP``) that BioDirFuse builds on, so it belongs as a
standalone baseline row.

PyKEEN's stock :class:`pykeen.models.CP` builds its head/tail/relation embeddings
internally and exposes no regularizer hook, so N3 cannot be attached from the outside.
``CPN3`` subclasses :class:`~pykeen.models.nbase.ERModel` with the same CP interaction
but injects an Lp regularizer into every representation. It is registered with PyKEEN's
``model_resolver`` so ``run.py`` can select it by the string ``CPN3`` from ``config.yaml``
exactly like any built-in model.

``rank`` defaults to **1**: ``CPInteraction`` sums over a ``(rank, embedding_dim)`` factor,
and ``rank=1`` is the classic Lacroix vector CP (an asymmetric DistMult with separate
head/tail embeddings). ``rank=embedding_dim`` would make each entity a d×d matrix that
overfits catastrophically on these small graphs. CP-N3 also needs reciprocal relations
(``create_inverse_triples: true``) to train — set in the recipe.
"""

from __future__ import annotations

from pykeen.models import model_resolver
from pykeen.models.nbase import ERModel
from pykeen.nn.modules import CPInteraction


class CPN3(ERModel):
    """Canonical Polyadic (CP) with N3/Lp regularization on all representations."""

    def __init__(
        self,
        *,
        embedding_dim: int = 200,
        rank: int | None = None,
        regularizer: str = "lp",
        regularizer_kwargs: dict | None = None,
        **kwargs,
    ) -> None:
        rank = rank or 1  # k=1 => Lacroix vector CP (asymmetric DistMult); see module docstring
        # N3 = Lp with p=3 (Lacroix 2018). Weight is tunable via config model_kwargs.
        regularizer_kwargs = regularizer_kwargs or {"p": 3.0, "weight": 0.01}

        def rep() -> dict:
            return dict(
                shape=(rank, embedding_dim),
                regularizer=regularizer,
                regularizer_kwargs=regularizer_kwargs,
            )

        super().__init__(
            interaction=CPInteraction,
            entity_representations_kwargs=[rep(), rep()],  # head + tail roles
            relation_representations_kwargs=rep(),
            **kwargs,
        )


# Register so `pipeline(model="CPN3")` / config `model: CPN3` resolves. Idempotent:
# a re-import (or a bundle that re-registers) must not raise.
if "cpn3" not in model_resolver.lookup_dict:
    model_resolver.register(CPN3)
