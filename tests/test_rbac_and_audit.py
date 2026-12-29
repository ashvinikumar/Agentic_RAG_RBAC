import tempfile
import unittest
from pathlib import Path

from app.agentic_rag import reciprocal_rank_fusion
from app.audit import AuditLogger
from app.rbac import ClearanceTier, UserContext, build_chroma_rbac_filter, verify_and_filter_chunks


class TestHierarchicalRBACAndAudit(unittest.TestCase):
    def test_role_clearance_hierarchy(self) -> None:
        junior = UserContext(user_id="u1", role="junior")
        exec_user = UserContext(user_id="u2", role="executive")
        director = UserContext(user_id="u3", role="director")

        self.assertEqual(junior.clearance, ClearanceTier.JUNIOR)
        self.assertEqual(exec_user.clearance, ClearanceTier.EXECUTIVE)
        self.assertEqual(director.clearance, ClearanceTier.DIRECTOR)

        self.assertEqual(build_chroma_rbac_filter(junior), {"clearance_level": {"$lte": 1}})
        self.assertEqual(build_chroma_rbac_filter(director), {"clearance_level": {"$lte": 3}})

    def test_defense_in_depth_chunk_filtering(self) -> None:
        chunks = [
            {"id": "c1", "text": "Onboarding handbook", "metadata": {"clearance_level": 1}},
            {"id": "c2", "text": "Quarterly roadmap", "metadata": {"clearance_level": 2}},
            {"id": "c3", "text": "M&A board memo", "metadata": {"clearance_level": 3}},
        ]
        exec_user = UserContext(user_id="u2", role="executive")
        allowed, blocked = verify_and_filter_chunks(chunks, exec_user)

        self.assertEqual([c["id"] for c in allowed], ["c1", "c2"])
        self.assertEqual(blocked, 1)

    def test_reciprocal_rank_fusion_merges_and_orders(self) -> None:
        q1_hits = [
            {"id": "doc_a", "similarity": 0.81, "metadata": {}},
            {"id": "doc_b", "similarity": 0.76, "metadata": {}},
        ]
        q2_hits = [
            {"id": "doc_b", "similarity": 0.88, "metadata": {}},
            {"id": "doc_c", "similarity": 0.70, "metadata": {}},
        ]
        fused = reciprocal_rank_fusion([q1_hits, q2_hits], top_n=3)
        self.assertEqual(fused[0]["id"], "doc_b")
        self.assertAlmostEqual(fused[0]["similarity"], 0.88)

    def test_audit_logger_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "audit.jsonl"
            logger = AuditLogger(str(log_file))
            logger.log_event(
                event_type="rag_query",
                user_id="ashvini",
                role="director",
                clearance_level=3,
                query="Summarize Q4 drug discovery compute budget",
                expanded_queries=["Q4 drug discovery compute budget"],
                retrieved_sources=["budget.pdf#p2"],
                fallback_triggered=False,
                latency_ms=142.7,
            )
            events = logger.read_recent(limit=10)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["user_id"], "ashvini")
            self.assertEqual(events[0]["clearance_level"], 3)


if __name__ == "__main__":
    unittest.main()
