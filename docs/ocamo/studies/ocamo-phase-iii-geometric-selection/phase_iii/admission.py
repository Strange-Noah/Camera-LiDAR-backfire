"""Compute a bounded lease from fresh provider receipts; never provisions resources."""
from datetime import datetime
from decimal import Decimal


def quote(remaining_usd, balance_usd, compute_usd_hour, temporary_usd_hour, storage_usd_hour,
          reserve_usd, captured, now, confirmed, stop_verified, validated_input):
    if any(t.tzinfo is None for t in (captured, now)) or not 0 <= (now-captured).total_seconds() <= 600:
        return dict(admitted=False, reason="STALE_OR_INVALID_PROVIDER_SNAPSHOT")
    if not confirmed:
        return dict(admitted=False, reason="PAID_PHASE_III_CONFIRMATION_REQUIRED")
    if not (stop_verified and validated_input):
        return dict(admitted=False,reason="INDEPENDENT_STOP_OR_DATA_NOT_ACCEPTED")
    net,balance,compute,disk,storage,reserve = map(lambda x: Decimal(str(x)),
        (remaining_usd,balance_usd,compute_usd_hour,temporary_usd_hour,storage_usd_hour,reserve_usd))
    if any(not x.is_finite() or x<0 for x in (net,balance,compute,disk,storage,reserve)) or compute == 0:
        return dict(admitted=False,reason="INVALID_COST")
    maximum = min(net,balance) - reserve
    rate = compute+disk+storage
    seconds = int(min(Decimal(24*3600),max(0, maximum/rate*3600)))
    cleanup = 300
    if seconds <= cleanup:
        return dict(admitted=False, reason="NET_BUDGET_CANNOT_COVER_CLEANUP")
    return dict(admitted=True,lease_seconds=seconds,work_seconds=seconds-cleanup,
                price_usd_hour=str(rate),maximum_estimated_charge_usd=str(rate*seconds/3600))
