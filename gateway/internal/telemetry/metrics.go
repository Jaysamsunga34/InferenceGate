package telemetry

import (
	"fmt"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

type MetricsRegistry struct {
	TotalRequests        int64
	SuccessfulRequests   int64
	FailedRequests       int64
	AdmissionRejections  int64
	ConstraintViolations int64
	TokensGenerated      int64
	ActiveRequests       int64
	CurrentQueueDepth    int64

	mu                  sync.RWMutex
	ModelRequestCounts  map[string]int64
	StrategyCounts      map[string]int64
	LatencySumSeconds   float64
	LatencyCount        int64
	TTFTSumMs           float64
	TTFTCount           int64
}

var GlobalMetrics = NewMetricsRegistry()

func NewMetricsRegistry() *MetricsRegistry {
	return &MetricsRegistry{
		ModelRequestCounts: make(map[string]int64),
		StrategyCounts:     make(map[string]int64),
	}
}

func (m *MetricsRegistry) RecordRequest(model, strategy string, duration time.Duration, ttftMs float64, tokens int64, success bool) {
	atomic.AddInt64(&m.TotalRequests, 1)
	if success {
		atomic.AddInt64(&m.SuccessfulRequests, 1)
	} else {
		atomic.AddInt64(&m.FailedRequests, 1)
	}
	atomic.AddInt64(&m.TokensGenerated, tokens)

	m.mu.Lock()
	defer m.mu.Unlock()
	if model != "" {
		m.ModelRequestCounts[model]++
	}
	if strategy != "" {
		m.StrategyCounts[strategy]++
	}
	m.LatencySumSeconds += duration.Seconds()
	m.LatencyCount++
	if ttftMs > 0 {
		m.TTFTSumMs += ttftMs
		m.TTFTCount++
	}
}

func (m *MetricsRegistry) RecordAdmissionRejection() {
	atomic.AddInt64(&m.AdmissionRejections, 1)
}

func (m *MetricsRegistry) RecordConstraintViolation() {
	atomic.AddInt64(&m.ConstraintViolations, 1)
}

func (m *MetricsRegistry) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	avgLatency := 0.0
	if m.LatencyCount > 0 {
		avgLatency = m.LatencySumSeconds / float64(m.LatencyCount)
	}
	avgTTFT := 0.0
	if m.TTFTCount > 0 {
		avgTTFT = m.TTFTSumMs / float64(m.TTFTCount)
	}

	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	fmt.Fprintf(w, "# HELP inferencegate_requests_total Total HTTP requests handled\n")
	fmt.Fprintf(w, "# TYPE inferencegate_requests_total counter\n")
	fmt.Fprintf(w, "inferencegate_requests_total %d\n", atomic.LoadInt64(&m.TotalRequests))

	fmt.Fprintf(w, "# HELP inferencegate_requests_success_total Successful inference requests\n")
	fmt.Fprintf(w, "# TYPE inferencegate_requests_success_total counter\n")
	fmt.Fprintf(w, "inferencegate_requests_success_total %d\n", atomic.LoadInt64(&m.SuccessfulRequests))

	fmt.Fprintf(w, "# HELP inferencegate_requests_failed_total Failed requests\n")
	fmt.Fprintf(w, "# TYPE inferencegate_requests_failed_total counter\n")
	fmt.Fprintf(w, "inferencegate_requests_failed_total %d\n", atomic.LoadInt64(&m.FailedRequests))

	fmt.Fprintf(w, "# HELP inferencegate_admission_rejections_total Rejected by admission controller\n")
	fmt.Fprintf(w, "# TYPE inferencegate_admission_rejections_total counter\n")
	fmt.Fprintf(w, "inferencegate_admission_rejections_total %d\n", atomic.LoadInt64(&m.AdmissionRejections))

	fmt.Fprintf(w, "# HELP inferencegate_constraint_violations_total SLA / Budget / Privacy constraint breaches\n")
	fmt.Fprintf(w, "# TYPE inferencegate_constraint_violations_total counter\n")
	fmt.Fprintf(w, "inferencegate_constraint_violations_total %d\n", atomic.LoadInt64(&m.ConstraintViolations))

	fmt.Fprintf(w, "# HELP inferencegate_active_requests Currently in-flight inference requests\n")
	fmt.Fprintf(w, "# TYPE inferencegate_active_requests gauge\n")
	fmt.Fprintf(w, "inferencegate_active_requests %d\n", atomic.LoadInt64(&m.ActiveRequests))

	fmt.Fprintf(w, "# HELP inferencegate_queue_depth Pending requests waiting for execution\n")
	fmt.Fprintf(w, "# TYPE inferencegate_queue_depth gauge\n")
	fmt.Fprintf(w, "inferencegate_queue_depth %d\n", atomic.LoadInt64(&m.CurrentQueueDepth))

	fmt.Fprintf(w, "# HELP inferencegate_tokens_generated_total Total output tokens produced\n")
	fmt.Fprintf(w, "# TYPE inferencegate_tokens_generated_total counter\n")
	fmt.Fprintf(w, "inferencegate_tokens_generated_total %d\n", atomic.LoadInt64(&m.TokensGenerated))

	fmt.Fprintf(w, "# HELP inferencegate_latency_average_seconds Average end-to-end request latency\n")
	fmt.Fprintf(w, "# TYPE inferencegate_latency_average_seconds gauge\n")
	fmt.Fprintf(w, "inferencegate_latency_average_seconds %.4f\n", avgLatency)

	fmt.Fprintf(w, "# HELP inferencegate_ttft_average_ms Average time to first token in ms\n")
	fmt.Fprintf(w, "# TYPE inferencegate_ttft_average_ms gauge\n")
	fmt.Fprintf(w, "inferencegate_ttft_average_ms %.2f\n", avgTTFT)

	for model, count := range m.ModelRequestCounts {
		fmt.Fprintf(w, "inferencegate_requests_by_model{model=\"%s\"} %d\n", model, count)
	}
	for strat, count := range m.StrategyCounts {
		fmt.Fprintf(w, "inferencegate_requests_by_strategy{strategy=\"%s\"} %d\n", strat, count)
	}
}
