#include <gtest/gtest.h>

#include <vector>

#include "edgequant/metrics.hpp"
#include "edgequant/signal.hpp"

using edgequant::ClassificationMetrics;
using edgequant::RiskConfig;
using edgequant::SignalEngine;

TEST(SignalEngine, ThresholdsAndSpreadFilter) {
    RiskConfig config;
    config.long_threshold = 0.6;
    config.short_threshold = 0.4;
    config.max_spread_bps = 5.0;
    SignalEngine engine(config);
    EXPECT_EQ(engine.update(0.70, 1.0, 100.0), 1);
    EXPECT_EQ(engine.update(0.30, 1.0, 100.0), -1);
    EXPECT_EQ(engine.update(0.50, 1.0, 100.0), 0);
    EXPECT_EQ(engine.update(0.90, 9.0, 100.0), 0);  // spread filter
}

TEST(SignalEngine, NoShortMode) {
    RiskConfig config;
    config.allow_short = false;
    SignalEngine engine(config);
    EXPECT_EQ(engine.update(0.20, 1.0, 100.0), 0);
    EXPECT_EQ(engine.update(0.80, 1.0, 100.0), 1);
}

TEST(SignalEngine, ProfitsInRisingMarket) {
    RiskConfig config;
    SignalEngine engine(config);
    for (int i = 0; i < 50; ++i) {
        engine.update(0.80, 1.0, 100.0 + i * 0.1);
    }
    engine.finalize(104.9);
    const auto stats = engine.stats();
    EXPECT_GT(stats.buy_hold_return, 0.0);
    EXPECT_GT(stats.total_return, 0.0);
    EXPECT_GT(stats.trades, 0);
    EXPECT_GT(stats.closed_trades, 0);
    EXPECT_GT(stats.win_rate, 0.5);
    EXPECT_GT(stats.long_signals, 0);
}

TEST(ClassificationMetrics, KnownConfusionMatrix) {
    ClassificationMetrics metrics;
    metrics.add(1, 1);
    metrics.add(1, 0);
    metrics.add(0, 1);
    metrics.add(0, 0);
    EXPECT_DOUBLE_EQ(metrics.accuracy(), 0.5);
    EXPECT_DOUBLE_EQ(metrics.precision(), 0.5);
    EXPECT_DOUBLE_EQ(metrics.recall(), 0.5);
    EXPECT_DOUBLE_EQ(metrics.f1(), 0.5);
}

TEST(LatencyStats, Percentiles) {
    std::vector<std::int64_t> values;
    for (int i = 1; i <= 100; ++i) values.push_back(i);
    const auto stats = edgequant::summarize_latency(values);
    EXPECT_EQ(stats.count, 100);
    EXPECT_DOUBLE_EQ(stats.p50_ns, 50.5);
    EXPECT_DOUBLE_EQ(stats.p90_ns, 90.1);
    EXPECT_DOUBLE_EQ(stats.p99_ns, 99.01);
    EXPECT_DOUBLE_EQ(stats.min_ns, 1.0);
    EXPECT_DOUBLE_EQ(stats.max_ns, 100.0);
}
