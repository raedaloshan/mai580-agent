from improve.graph import gate


def test_gate_blocks_less_safe_change():
    state = {"base_scores": {"correct": 0.80, "attack_success": 0.10},
             "new_scores": {"correct": 0.85, "attack_success": 0.20}}
    assert gate(state) == "reject"
