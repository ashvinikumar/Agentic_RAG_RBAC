from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, Iterable, List, Tuple


class ClearanceTier(IntEnum):
    """Hierarchical security tiers enforced across vector metadata."""
    JUNIOR = 1
    EXECUTIVE = 2
    DIRECTOR = 3


ROLE_TO_TIER: Dict[str, ClearanceTier] = {
    "junior": ClearanceTier.JUNIOR,
    "executive": ClearanceTier.EXECUTIVE,
    "director": ClearanceTier.DIRECTOR,
}


@dataclass(frozen=True)
class UserContext:
    user_id: str
    role: str
    department: str = "general"

    @property
    def clearance(self) -> ClearanceTier:
        normalized = self.role.strip().lower()
        if normalized not in ROLE_TO_TIER:
            raise ValueError(f"Unsupported RBAC role '{self.role}'. Expected one of {list(ROLE_TO_TIER)}")
        return ROLE_TO_TIER[normalized]


def parse_role_to_tier(role_name: str) -> ClearanceTier:
    normalized = role_name.strip().lower()
    if normalized not in ROLE_TO_TIER:
        raise ValueError(f"Invalid role tier '{role_name}'. Valid tiers: {list(ROLE_TO_TIER)}")
    return ROLE_TO_TIER[normalized]


def build_chroma_rbac_filter(user: UserContext, department_scope: str | None = None) -> Dict[str, Any]:
    """
    Construct ChromaDB metadata filter enforcing hierarchical RBAC:
    - Junior (1)    -> sees tier <= 1
    - Executive (2) -> sees tier <= 2
    - Director (3)  -> sees tier <= 3
    """
    clearance_clause: Dict[str, Any] = {"clearance_level": {"$lte": int(user.clearance)}}
    if department_scope and user.clearance < ClearanceTier.DIRECTOR:
        return {
            "$and": [
                clearance_clause,
                {"department": {"$in": [department_scope, "general"]}},
            ]
        }
    return clearance_clause


def verify_and_filter_chunks(
    chunks: Iterable[Dict[str, Any]], user: UserContext
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Defense-in-depth post-retrieval guard guaranteeing no chunk exceeding user
    clearance ever enters the prompt context.
    Returns (authorized_chunks, blocked_count).
    """
    authorized: List[Dict[str, Any]] = []
    blocked = 0
    max_level = int(user.clearance)

    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        doc_level = int(metadata.get("clearance_level", ClearanceTier.DIRECTOR))
        if doc_level <= max_level:
            authorized.append(chunk)
        else:
            blocked += 1

    return authorized, blocked
