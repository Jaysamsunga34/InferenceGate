package admission

import (
	"errors"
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
}

func NewAdmissionController(rate float64, burst int) *AdmissionController {
	return &AdmissionController{
		limiter:       NewTokenBucket(rate, burst),
		maxPromptLen:  65536,
		maxTokensMax:  4096,
		clientBuckets: make(map[string]*TokenBucket),
		rate:          rate,
		burst:         burst,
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
