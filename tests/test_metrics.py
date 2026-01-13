from src.eval.metrics import compute_ucr, compute_src
from src.verify.nli_verifier import ClaimVerification

def test_metrics_computation():
    verifications = [
        ClaimVerification(claim_id="c1", label="SUPPORTED", confidence=0.9),
        ClaimVerification(claim_id="c2", label="UNSUPPORTED", confidence=0.1),
        ClaimVerification(claim_id="c3", label="PARTIAL", confidence=0.5),
        ClaimVerification(claim_id="c4", label="UNSUPPORTED", confidence=0.2),
    ]
    
    ucr = compute_ucr(verifications)
    src = compute_src(verifications)
    
    assert ucr == 0.5 # 2/4
    assert src == 0.25 # 1/4
