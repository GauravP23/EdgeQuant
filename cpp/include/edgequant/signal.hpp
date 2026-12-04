#pragma once

#include <cstdint>

namespace edgequant {

struct RiskConfig {
    double long_threshold = 0.60;
    double short_threshold = 0.40;
    double max_spread_bps = 6.0;
    double commission_bps = 0.5;
    int min_hold_events = 0;
    bool allow_short = true;
    double initial_capital = 100'000.0;
};

struct TradingStats {
    double total_return = 0.0;
    double buy_hold_return = 0.0;
    double final_equity = 0.0;
    double max_drawdown = 0.0;
    double win_rate = 0.0;
    double avg_trade_return = 0.0;
    std::int64_t trades = 0;
    std::int64_t closed_trades = 0;
    std::int64_t wins = 0;
    std::int64_t long_signals = 0;
    std::int64_t short_signals = 0;
    std::int64_t flat_signals = 0;
};

/// Long/short signal + simple risk filter + mark-to-market P&L.
class SignalEngine {
public:
    explicit SignalEngine(RiskConfig config = {});
    int update(double p_up, double spread_bps, double mid);
    void finalize(double mid);
    TradingStats stats() const;
    int position() const { return position_; }
    double equity() const { return equity_; }

private:
    RiskConfig config_;
    int position_ = 0;
    double equity_ = 0.0;
    double peak_ = 0.0;
    double prev_equity_ = 0.0;
    double prev_mid_ = 0.0;
    double first_mid_ = 0.0;
    double last_mid_ = 0.0;
    double entry_mid_ = 0.0;
    double entry_cost_bps_ = 0.0;
    double last_spread_bps_ = 0.0;
    double max_drawdown_ = 0.0;
    double sum_returns_ = 0.0;
    double sumsq_returns_ = 0.0;
    double trade_return_sum_ = 0.0;
    std::int64_t return_count_ = 0;
    std::int64_t bars_since_trade_ = 0;
    std::int64_t trades_ = 0;
    std::int64_t closed_ = 0;
    std::int64_t wins_ = 0;
    std::int64_t long_signals_ = 0;
    std::int64_t short_signals_ = 0;
    std::int64_t flat_signals_ = 0;
    bool started_ = false;
};

}  // namespace edgequant
