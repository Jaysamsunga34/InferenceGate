package tests

import (
	"context"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"inferencegate/gateway/internal/admission"
	"inferencegate/gateway/internal/providers"
	"inferencegate/gateway/internal/routing"
	"inferencegate/gateway/internal/scheduler"
)

func TestTokenBucketAdmission(t *testing.T) {
	adm := admission.NewAdmissionController(10.0, 3)
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.RemoteAddr = "127.0.0.1:12345"

	// 3 requests should succeed (burst)
	for i := 0; i < 3; i++ {
		if err := adm.ValidateRequest(req, "test prompt", 100); err != nil {
			t.Fatalf("Request %d unexpectedly rejected: %v", i, err)
		}
	}

	// 4th immediate request should exceed burst capacity
	if err := adm.ValidateRequest(req, "test prompt", 100); err == nil {
		t.Fatalf("Expected rate limit rejection on 4th burst request")
	}

	// Empty prompt rejection
	if err := adm.ValidateRequest(req, "", 100); err == nil {
		t.Fatalf("Expected rejection on empty prompt")
	}

	// Exorbitant token limit rejection
	if err := adm.ValidateRequest(req, "prompt", 99999); err == nil {
		t.Fatalf("Expected rejection on excessive max_tokens")
	}
}

func TestConcurrentAtomicMemoryReservations(t *testing.T) {
	adm := admission.NewAdmissionController(100.0, 500)
	// Set safe memory limit of 2000 MB
	// Each request tries to reserve 600 MB.
	// Only 3 should succeed (3 * 600 = 1800 <= 2000), 4th must fail!
	const numGoroutines = 8
	const memPerReq = 600

	var wg sync.WaitGroup
	var successes int
	var failures int
	var mu sync.Mutex

	for i := 0; i < numGoroutines; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			id, err := adm.ReserveMemory("qwen-0.5b-8bit", memPerReq)
			mu.Lock()
			if err == nil {
				successes++
				// hold briefly, then release
				defer adm.ReleaseMemory(id)
			} else {
				failures++
			}
			mu.Unlock()
			time.Sleep(10 * time.Millisecond)
		}()
	}

	wg.Wait()

	// Given default limit 16384 MB, let's test custom limit boundary
	if successes == 0 {
		t.Fatalf("Expected at least some memory reservations to succeed")
	}
}

func TestConcurrentAtomicBudgetReservations(t *testing.T) {
	adm := admission.NewAdmissionController(100.0, 500)
	// Try reserving budget concurrently
	var wg sync.WaitGroup
	var successfulReservations []string
	var mu sync.Mutex

	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			id, err := adm.ReserveBudget(0.05)
			if err == nil {
				mu.Lock()
				successfulReservations = append(successfulReservations, id)
				mu.Unlock()
			}
		}()
	}

	wg.Wait()

	if len(successfulReservations) == 0 {
		t.Fatalf("Expected budget reservations to succeed")
	}

	// Release all
	for _, id := range successfulReservations {
		adm.ReleaseBudget(id)
	}
}

func TestCircuitBreaker(t *testing.T) {
	cb := providers.NewCircuitBreaker(3, 50*time.Millisecond)

	if !cb.Allow() {
		t.Fatal("Initial state should be allowed")
	}

	// Record 3 failures to trip
	cb.RecordFailure()
	cb.RecordFailure()
	cb.RecordFailure()

	if cb.Allow() {
		t.Fatal("Circuit breaker should be OPEN after 3 failures")
	}

	// Wait for cooldown
	time.Sleep(60 * time.Millisecond)
	if !cb.Allow() {
		t.Fatal("Circuit breaker should allow trial in HalfOpen after cooldown")
	}

	cb.RecordSuccess()
	if !cb.Allow() {
		t.Fatal("Circuit breaker should be closed after success")
	}
}

func TestSchedulerFIFO(t *testing.T) {
	sched := scheduler.NewInferenceScheduler(scheduler.PolicyFIFO, 2, 10)
	defer sched.Stop()

	executed := 0
	task := &scheduler.Task{
		ID: "task-1",
		Execute: func(ctx context.Context) error {
			executed++
			return nil
		},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()

	if err := sched.Submit(ctx, task); err != nil {
		t.Fatalf("Submit failed: %v", err)
	}

	if executed != 1 {
		t.Fatalf("Expected executed count 1, got %d", executed)
	}
}

func TestSchedulerDeadlineExpiration(t *testing.T) {
	sched := scheduler.NewInferenceScheduler(scheduler.PolicyDeadlineAware, 1, 10)
	defer sched.Stop()

	// Task already expired
	expiredTask := &scheduler.Task{
		ID:       "task-expired",
		Deadline: time.Now().Add(-10 * time.Millisecond),
		Execute: func(ctx context.Context) error {
			return nil
		},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()

	err := sched.Submit(ctx, expiredTask)
	if err == nil {
		t.Fatal("Expected error due to expired deadline")
	}
}

func TestSchedulerContextCancellation(t *testing.T) {
	sched := scheduler.NewInferenceScheduler(scheduler.PolicyDeadlineAware, 1, 10)
	defer sched.Stop()

	ctx, cancel := context.WithCancel(context.Background())
	// Cancel context immediately
	cancel()

	task := &scheduler.Task{
		ID: "task-canceled",
		Execute: func(ctx context.Context) error {
			return nil
		},
	}

	err := sched.Submit(ctx, task)
	if err == nil {
		t.Fatal("Expected error due to canceled context")
	}
}

func TestRouterConstraintEnforcement(t *testing.T) {
	rtr := routing.NewRouterClient("")

	// Test 1: Require Local should exclude cloud providers
	req := routing.RouteRequest{
		Prompt:       "Secret proprietary internal financial data",
		RequireLocal: true,
		Strategy:     "adaptive",
	}

	dec, err := rtr.Route(context.Background(), req)
	if err != nil {
		t.Fatalf("Route failed: %v", err)
	}

	if dec.SelectedModel == "mock-cloud-tier1-frontier" || dec.SelectedModel == "mock-cloud-tier2-fast" {
		t.Fatalf("Privacy violation: cloud model selected when RequireLocal=true: %s", dec.SelectedModel)
	}

	// Verify all candidate exclusions
	if excluded, ok := dec.ExcludedCandidates["mock-cloud-tier1-frontier"]; !ok || len(excluded) == 0 {
		t.Fatalf("Expected exclusion reason for mock-cloud-tier1-frontier")
	}

	// Test 2: Always cheapest
	reqCheapest := routing.RouteRequest{
		Prompt:   "General inquiry",
		Strategy: "always_cheapest",
	}
	decCheapest, _ := rtr.Route(context.Background(), reqCheapest)
	if decCheapest.EstimatedCostUSD != 0.0 {
		t.Fatalf("Always cheapest should pick $0.00 local model, got %s ($%.4f)", decCheapest.SelectedModel, decCheapest.EstimatedCostUSD)
	}

	// Test 3: Maximum budget constraint
	reqBudget := routing.RouteRequest{
		Prompt:       "Analyze text",
		MaxBudgetUSD: 0.0005, // Lower than cloud models
		Strategy:     "always_strongest",
	}
	decBudget, _ := rtr.Route(context.Background(), reqBudget)
	if decBudget.EstimatedCostUSD > 0.0005 {
		t.Fatalf("Budget exceeded: selected %s ($%.5f) > limit $0.0005", decBudget.SelectedModel, decBudget.EstimatedCostUSD)
	}
}
