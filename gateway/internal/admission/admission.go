package admission

import (
	"errors"
	"fmt"
	"net/http"
	"sync"
	"time"
)

type TokenBucket struct {
	capacity   float64
	tokens     float64
	refillRate float64
	lastRefill time.Time
	mu         sync.Mutex
}

func NewTokenBucket(rate float64, burst int) *TokenBucket {
	return &TokenBucket{
		capacity:   float64(burst),
		tokens:     float64(burst),
		refillRate: rate,
		lastRefill: time.Now(),
	}
}

func (tb *TokenBucket) Allow() bool {
	tb.mu.Lock()
	defer tb.mu.Unlock()

	now := time.Now()
	elapsed := now.Sub(tb.lastRefill).Seconds()
	tb.tokens = tb.tokens + elapsed*tb.refillRate
	if tb.tokens > tb.capacity {
		tb.tokens = tb.capacity
	}
	tb.lastRefill = now

	if tb.tokens >= 1.0 {
		tb.tokens -= 1.0
		return true
	}
	return false
}

type AdmissionController struct {
	limiter       *TokenBucket
	maxPromptLen  int
	maxTokensMax  int
	mu            sync.RWMutex
	clientBuckets map[string]*TokenBucket
	rate          float64
	burst         int

	// Atomic concurrent resource & budget reservations
	resMu               sync.Mutex
	maxTotalBudgetUSD   float64
	currentReservedUSD  float64
	maxTotalMemoryMB    int
	currentReservedMB   int
	budgetReservations  map[string]float64
	memoryReservations  map[string]int
	nextReservationSeq  uint64
}

func NewAdmissionController(rate float64, burst int) *AdmissionController {
	return &AdmissionController{
		limiter:             NewTokenBucket(rate, burst),
		maxPromptLen:        65536,
		maxTokensMax:        4096,
		clientBuckets:       make(map[string]*TokenBucket),
		rate:                rate,
		burst:               burst,
		maxTotalBudgetUSD:   1.00,  // Safe global limit
		maxTotalMemoryMB:    16384, // Safe unified memory limit (16 GB)
		budgetReservations:  make(map[string]float64),
		memoryReservations:  make(map[string]int),
	}
}

func (ac *AdmissionController) ValidateRequest(r *http.Request, prompt string, maxTokens int) error {
	clientIP := r.RemoteAddr
	ac.mu.Lock()
	bucket, exists := ac.clientBuckets[clientIP]
	if !exists {
		bucket = NewTokenBucket(ac.rate, ac.burst)
		ac.clientBuckets[clientIP] = bucket
	}
	ac.mu.Unlock()

	if !bucket.Allow() {
		return errors.New("rate limit exceeded: back off before retrying")
	}

	if len(prompt) == 0 {
		return errors.New("prompt cannot be empty")
	}
	if len(prompt) > ac.maxPromptLen {
		return errors.New("prompt exceeds maximum permitted length (64KB)")
	}
	if maxTokens > ac.maxTokensMax {
		return errors.New("max_tokens exceeds maximum allowed limit (4096)")
	}

	return nil
}

// ReserveBudget atomically validates and holds budget allocation for in-flight requests.
func (ac *AdmissionController) ReserveBudget(maxCostUSD float64) (string, error) {
	if maxCostUSD <= 0 {
		return "", nil
	}
	ac.resMu.Lock()
	defer ac.resMu.Unlock()

	if ac.currentReservedUSD+maxCostUSD > ac.maxTotalBudgetUSD {
		return "", fmt.Errorf("concurrent budget limit exceeded: current $%.4f + $%.4f > cap $%.4f",
			ac.currentReservedUSD, maxCostUSD, ac.maxTotalBudgetUSD)
	}

	ac.nextReservationSeq++
	id := fmt.Sprintf("res-b-%d", ac.nextReservationSeq)
	ac.budgetReservations[id] = maxCostUSD
	ac.currentReservedUSD += maxCostUSD
	return id, nil
}

func (ac *AdmissionController) ReleaseBudget(resID string) {
	if resID == "" {
		return
	}
	ac.resMu.Lock()
	defer ac.resMu.Unlock()
	if val, ok := ac.budgetReservations[resID]; ok {
		ac.currentReservedUSD -= val
		delete(ac.budgetReservations, resID)
	}
}

// ReserveMemory atomically validates and reserves unified memory footprint for concurrent model serving.
func (ac *AdmissionController) ReserveMemory(modelID string, memoryMB int) (string, error) {
	if memoryMB <= 0 {
		return "", nil
	}
	ac.resMu.Lock()
	defer ac.resMu.Unlock()

	if ac.currentReservedMB+memoryMB > ac.maxTotalMemoryMB {
		return "", fmt.Errorf("concurrent memory allocation limit exceeded: current %dMB + %dMB > limit %dMB",
			ac.currentReservedMB, memoryMB, ac.maxTotalMemoryMB)
	}

	ac.nextReservationSeq++
	id := fmt.Sprintf("res-m-%d", ac.nextReservationSeq)
	ac.memoryReservations[id] = memoryMB
	ac.currentReservedMB += memoryMB
	return id, nil
}

func (ac *AdmissionController) ReleaseMemory(resID string) {
	if resID == "" {
		return
	}
	ac.resMu.Lock()
	defer ac.resMu.Unlock()
	if val, ok := ac.memoryReservations[resID]; ok {
		ac.currentReservedMB -= val
		delete(ac.memoryReservations, resID)
	}
}
