#include "edgequant/signal.hpp"

#include <algorithm>
#include <cmath>

namespace edgequant {

SignalEngine::SignalEngine(RiskConfig config) : config_(config) {
    equity_ = config_.initial_capital;
    peak_ = equity_;
    prev_equity_ = equity_;
}

int SignalEngine::update(double p_up, double spread_bps, double mid) {
    if (!started_) {
        started_ = true;
        prev_mid_ = mid;
        first_mid_ = mid;
    } else if (prev_mid_ > 0.0) {
        equity_ *= 1.0 + position_ * (mid / prev_mid_ - 1.0);
    }

    int target = 0;
    if (spread_bps <= config_.max_spread_bps) {
        if (p_up >= config_.long_threshold) {
            target = 1;
        } else if (p_up <= config_.short_threshold && config_.allow_short) {
            target = -1;
        }
    }
    // Risk filter: suppress churn by forcing a minimum holding period. Entry
    // from flat is always allowed; exits/flips wait for the hold to elapse.
    if (position_ != 0 && target != position_ &&
        bars_since_trade_ < config_.min_hold_events) {
        target = position_;
    }
    if (target == 1) {
        ++long_signals_;
    } else if (target == -1) {
        ++short_signals_;
    } else {
        ++flat_signals_;
    }

    if (target != position_) {
        const double half_spread = std::max(spread_bps, 0.0) / 2.0;
        const double cost_bps = config_.commission_bps + half_spread;
        const double units = std::abs(static_cast<double>(target - position_));
        equity_ *= 1.0 - cost_bps * units / 10'000.0;
        if (position_ != 0) {
            const double segment =
                position_ * (mid / entry_mid_ - 1.0) -
                (entry_cost_bps_ + cost_bps) / 10'000.0;
            trade_return_sum_ += segment;
            ++closed_;
            if (segment > 0.0) ++wins_;
        }
        if (target != 0) {
            entry_mid_ = mid;
            entry_cost_bps_ = cost_bps;
        }
        ++trades_;
        position_ = target;
        bars_since_trade_ = 0;
    } else {
        ++bars_since_trade_;
    }

    const double event_return = prev_equity_ > 0.0 ? equity_ / prev_equity_ - 1.0 : 0.0;
    prev_equity_ = equity_;
    sum_returns_ += event_return;
    sumsq_returns_ += event_return * event_return;
    ++return_count_;
    peak_ = std::max(peak_, equity_);
    max_drawdown_ = std::min(max_drawdown_, equity_ / peak_ - 1.0);
    prev_mid_ = mid;
    last_mid_ = mid;
    last_spread_bps_ = spread_bps;
    return target;
}

void SignalEngine::finalize(double mid) {
    last_mid_ = mid;
    if (position_ != 0) {
        const double cost_bps = config_.commission_bps + last_spread_bps_ / 2.0;
        equity_ *= 1.0 - cost_bps / 10'000.0;
        const double segment =
            position_ * (mid / entry_mid_ - 1.0) -
            (entry_cost_bps_ + cost_bps) / 10'000.0;
        trade_return_sum_ += segment;
        ++closed_;
        if (segment > 0.0) ++wins_;
        ++trades_;
        position_ = 0;
    }
    peak_ = std::max(peak_, equity_);
    max_drawdown_ = std::min(max_drawdown_, equity_ / peak_ - 1.0);
}

TradingStats SignalEngine::stats() const {
    TradingStats out;
    out.total_return = equity_ / config_.initial_capital - 1.0;
    out.final_equity = equity_;
    out.max_drawdown = max_drawdown_;
    out.trades = trades_;
    out.closed_trades = closed_;
    out.wins = wins_;
    out.win_rate = closed_ > 0 ? static_cast<double>(wins_) / closed_ : 0.0;
    out.avg_trade_return = closed_ > 0 ? trade_return_sum_ / closed_ : 0.0;
    out.buy_hold_return = first_mid_ > 0.0 ? last_mid_ / first_mid_ - 1.0 : 0.0;
    out.long_signals = long_signals_;
    out.short_signals = short_signals_;
    out.flat_signals = flat_signals_;
    return out;
}

}  // namespace edgequant
