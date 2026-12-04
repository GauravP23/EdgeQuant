// Event replay: feature extraction -> ONNX inference -> signal/risk -> metrics.
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "edgequant/csv.hpp"
#include "edgequant/features.hpp"
#include "edgequant/metrics.hpp"
#include "edgequant/onnx_model.hpp"
#include "edgequant/signal.hpp"

namespace {

using Clock = std::chrono::steady_clock;

std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               Clock::now().time_since_epoch())
        .count();
}

std::string argument(int argc, char** argv, const std::string& name,
                     const std::string& fallback = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return fallback;
}

double double_argument(int argc, char** argv, const std::string& name, double fallback) {
    const std::string value = argument(argc, argv, name);
    return value.empty() ? fallback : std::stod(value);
}

double peak_rss_mb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream stream(line.substr(6));
            double kb = 0.0;
            stream >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

void write_latency(std::ostream& out, const char* name,
                   const edgequant::LatencyStats& stats) {
    out << "    \"" << name << "\": {\"count\": " << stats.count
        << ", \"mean_ns\": " << stats.mean_ns << ", \"min_ns\": " << stats.min_ns
        << ", \"p50_ns\": " << stats.p50_ns << ", \"p90_ns\": " << stats.p90_ns
        << ", \"p95_ns\": " << stats.p95_ns << ", \"p99_ns\": " << stats.p99_ns
        << ", \"p999_ns\": " << stats.p999_ns << ", \"max_ns\": " << stats.max_ns
        << "}";
}

struct Args {
    std::string data;
    std::string model;
    std::string out;
    std::string predictions;
    std::size_t limit = 0;
    std::size_t eval_start = 0;
    int runs = 3;
    int warmup_runs = 1;
    edgequant::RiskConfig risk;
};

struct PredictionRow {
    std::int64_t timestamp_ns;
    double mid;
    double p_up;
    int signal;
    int label;
    double equity;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args;
        args.data = argument(argc, argv, "--data");
        args.model = argument(argc, argv, "--model");
        args.out = argument(argc, argv, "--out");
        args.predictions = argument(argc, argv, "--predictions-out");
        args.limit = std::stoull(argument(argc, argv, "--limit", "0"));
        args.eval_start = std::stoull(argument(argc, argv, "--eval-start", "0"));
        args.runs = std::stoi(argument(argc, argv, "--runs", "3"));
        args.warmup_runs = std::stoi(argument(argc, argv, "--warmup-runs", "1"));
        args.risk.long_threshold = double_argument(argc, argv, "--long-threshold", 0.60);
        args.risk.short_threshold = double_argument(argc, argv, "--short-threshold", 0.40);
        args.risk.max_spread_bps = double_argument(argc, argv, "--max-spread-bps", 6.0);
        args.risk.commission_bps = double_argument(argc, argv, "--commission-bps", 0.5);
        args.risk.min_hold_events = std::stoi(argument(argc, argv, "--min-hold", "20"));
        args.risk.allow_short = argument(argc, argv, "--allow-short", "true") != "false";
        if (args.data.empty() || args.model.empty()) {
            std::cerr << "usage: edgequant_replay --data FILE --model FILE "
                         "[--out FILE] [--runs N] [--warmup-runs N] [--eval-start N]\n";
            return 2;
        }
        if (args.runs < 1 || args.warmup_runs < 0) {
            throw std::runtime_error("runs must be >= 1 and warmup-runs >= 0");
        }

        const auto events = edgequant::load_events(args.data, args.limit);
        if (args.eval_start >= events.size()) {
            throw std::runtime_error("eval-start is beyond the data");
        }
        edgequant::OnnxModel model(args.model, 1);

        std::vector<std::int64_t> feature_latency;
        std::vector<std::int64_t> inference_latency;
        std::vector<std::int64_t> signal_latency;
        std::vector<std::int64_t> total_latency;
        const std::size_t estimated = (events.size() - args.eval_start) *
                                      static_cast<std::size_t>(args.runs);
        feature_latency.reserve(estimated);
        inference_latency.reserve(estimated);
        signal_latency.reserve(estimated);
        total_latency.reserve(estimated);

        edgequant::ClassificationMetrics classification;
        edgequant::TradingStats trading;
        std::vector<PredictionRow> prediction_rows;
        std::size_t evaluated_events = 0;
        double wall_seconds = 0.0;
        double cpu_seconds = 0.0;
        double last_mid = 0.0;

        const int total_runs = args.warmup_runs + args.runs;
        for (int run = 0; run < total_runs; ++run) {
            const bool measured = run >= args.warmup_runs;
            edgequant::FeatureExtractor extractor;
            edgequant::SignalEngine engine(args.risk);
            edgequant::ClassificationMetrics run_metrics;
            std::vector<PredictionRow> run_predictions;
            std::size_t run_evaluated = 0;
            bool have_mid = false;

            rusage before_usage{};
            if (measured) getrusage(RUSAGE_SELF, &before_usage);
            const auto wall_start = Clock::now();

            for (std::size_t row = 0; row < events.size(); ++row) {
                const auto& event = events[row];
                if (row < args.eval_start) {
                    extractor.update(event);
                    continue;
                }
                const auto t0 = now_ns();
                const auto features = extractor.update(event);
                const auto t1 = now_ns();
                if (!features.valid) continue;
                const double probability = model.predict(features.values.data());
                const auto t2 = now_ns();
                const int signal =
                    engine.update(probability, features.spread_bps, features.mid);
                const auto t3 = now_ns();
                last_mid = features.mid;
                have_mid = true;

                if (measured) {
                    feature_latency.push_back(t1 - t0);
                    inference_latency.push_back(t2 - t1);
                    signal_latency.push_back(t3 - t2);
                    total_latency.push_back(t3 - t0);
                    if (event.label >= 0) {
                        run_metrics.add(event.label, probability >= 0.5 ? 1 : 0);
                    }
                    if (run == total_runs - 1) {
                        run_predictions.push_back({event.timestamp_ns, features.mid, probability,
                                                   signal, event.label, engine.equity()});
                    }
                    ++run_evaluated;
                }
            }
            if (have_mid) engine.finalize(last_mid);

            const auto wall_end = Clock::now();
            if (measured) {
                rusage after_usage{};
                getrusage(RUSAGE_SELF, &after_usage);
                wall_seconds += std::chrono::duration<double>(wall_end - wall_start).count();
                cpu_seconds +=
                    (after_usage.ru_utime.tv_sec - before_usage.ru_utime.tv_sec) +
                    (after_usage.ru_utime.tv_usec - before_usage.ru_utime.tv_usec) / 1e6 +
                    (after_usage.ru_stime.tv_sec - before_usage.ru_stime.tv_sec) +
                    (after_usage.ru_stime.tv_usec - before_usage.ru_stime.tv_usec) / 1e6;
                classification = run_metrics;
                trading = engine.stats();
                evaluated_events = run_evaluated;
                if (run == total_runs - 1) prediction_rows = std::move(run_predictions);
            }
        }
        if (evaluated_events == 0) throw std::runtime_error("no valid evaluation events");

        const auto feature_stats = edgequant::summarize_latency(feature_latency);
        const auto inference_stats = edgequant::summarize_latency(inference_latency);
        const auto signal_stats = edgequant::summarize_latency(signal_latency);
        const auto total_stats = edgequant::summarize_latency(total_latency);
        const double throughput =
            wall_seconds > 0.0
                ? static_cast<double>(evaluated_events) * args.runs / wall_seconds
                : 0.0;
        const double utilization =
            wall_seconds > 0.0 ? 100.0 * cpu_seconds / wall_seconds : 0.0;

        std::ostringstream json;
        json << std::setprecision(8);
        json << "{\n";
        json << "  \"engine\": \"cpp\",\n";
        json << "  \"model\": \"" << edgequant::json_escape(args.model) << "\",\n";
        json << "  \"data\": \"" << edgequant::json_escape(args.data) << "\",\n";
        json << "  \"rows_loaded\": " << events.size() << ",\n";
        json << "  \"eval_start\": " << args.eval_start << ",\n";
        json << "  \"evaluated_events\": " << evaluated_events << ",\n";
        json << "  \"measured_runs\": " << args.runs << ",\n";
        json << "  \"warmup_runs\": " << args.warmup_runs << ",\n";
        json << "  \"input_features\": " << model.input_size() << ",\n";
        json << "  \"model_size_bytes\": "
             << std::filesystem::file_size(args.model) << ",\n";
        json << "  \"thresholds\": {\"long\": " << args.risk.long_threshold
             << ", \"short\": " << args.risk.short_threshold
             << ", \"max_spread_bps\": " << args.risk.max_spread_bps
             << ", \"min_hold_events\": " << args.risk.min_hold_events << "},\n";
        json << "  \"accuracy\": " << classification.accuracy() << ",\n";
        json << "  \"precision\": " << classification.precision() << ",\n";
        json << "  \"recall\": " << classification.recall() << ",\n";
        json << "  \"f1\": " << classification.f1() << ",\n";
        json << "  \"labelled_events\": " << classification.rows << ",\n";
        json << "  \"confusion\": {\"tp\": " << classification.tp
             << ", \"fp\": " << classification.fp << ", \"fn\": " << classification.fn
             << ", \"tn\": " << classification.tn << "},\n";
        json << "  \"signal_counts\": {\"long\": " << trading.long_signals
             << ", \"short\": " << trading.short_signals
             << ", \"flat\": " << trading.flat_signals << "},\n";
        json << "  \"pnl\": {\"total_return\": " << trading.total_return
             << ", \"buy_hold_return\": " << trading.buy_hold_return
             << ", \"final_equity\": " << trading.final_equity
             << ", \"max_drawdown\": " << trading.max_drawdown
             << ", \"win_rate\": " << trading.win_rate
             << ", \"avg_trade_return\": " << trading.avg_trade_return
             << ", \"trades\": " << trading.trades
             << ", \"closed_trades\": " << trading.closed_trades
             << ", \"wins\": " << trading.wins << "},\n";
        json << "  \"latency_ns\": {\n";
        write_latency(json, "feature", feature_stats);
        json << ",\n";
        write_latency(json, "inference", inference_stats);
        json << ",\n";
        write_latency(json, "signal", signal_stats);
        json << ",\n";
        write_latency(json, "total", total_stats);
        json << "\n  },\n";
        json << "  \"throughput_events_per_sec\": " << throughput << ",\n";
        json << "  \"cpu\": {\"wall_seconds\": " << wall_seconds
             << ", \"cpu_seconds\": " << cpu_seconds
             << ", \"utilization_percent\": " << utilization
             << ", \"peak_rss_mb\": " << peak_rss_mb() << "},\n";
        json << "  \"onnxruntime_version\": \""
             << edgequant::json_escape(Ort::GetVersionString()) << "\"\n";
        json << "}\n";

        const std::string document = json.str();
        if (!args.out.empty()) {
            std::ofstream out(args.out);
            if (!out) throw std::runtime_error("cannot open output file: " + args.out);
            out << document;
        }
        if (!args.predictions.empty()) {
            std::ofstream out(args.predictions);
            if (!out) throw std::runtime_error("cannot open predictions file");
            out << "timestamp_ns,mid,p_up,signal,label,equity\n";
            out << std::setprecision(8);
            for (const auto& row : prediction_rows) {
                out << row.timestamp_ns << ',' << row.mid << ',' << row.p_up << ','
                    << row.signal << ',' << row.label << ',' << row.equity << '\n';
            }
        }
        std::cout << document;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
