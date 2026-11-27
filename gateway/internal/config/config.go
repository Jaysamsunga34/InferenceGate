package config

import (
	"os"
	"strconv"
	"time"
)

type Config struct {
	Port                int
	InferenceBackendURL string
	MLRouterURL         string
	MaxConcurrentReqs   int
	MaxQueueSize        int
	DefaultTimeout      time.Duration
	RateLimitRPS        float64
	RateLimitBurst      int
	EnableAuth          bool
	APIKey              string
}

func LoadConfig() *Config {
	port, _ := strconv.Atoi(getEnv("PORT", "8080"))
	maxConc, _ := strconv.Atoi(getEnv("MAX_CONCURRENT_REQUESTS", "8"))
	maxQueue, _ := strconv.Atoi(getEnv("MAX_QUEUE_SIZE", "64"))
	timeoutSec, _ := strconv.Atoi(getEnv("DEFAULT_TIMEOUT_SEC", "60"))
	rps, _ := strconv.ParseFloat(getEnv("RATE_LIMIT_RPS", "50.0"), 64)
	burst, _ := strconv.Atoi(getEnv("RATE_LIMIT_BURST", "100"))

	return &Config{
		Port:                port,
		InferenceBackendURL: getEnv("INFERENCE_BACKEND_URL", "http://127.0.0.1:8081"),
		MLRouterURL:         getEnv("ML_ROUTER_URL", "http://127.0.0.1:8082"),
		MaxConcurrentReqs:   maxConc,
		MaxQueueSize:        maxQueue,
		DefaultTimeout:      time.Duration(timeoutSec) * time.Second,
		RateLimitRPS:        rps,
		RateLimitBurst:      burst,
		EnableAuth:          os.Getenv("GATEWAY_API_KEY") != "",
		APIKey:              os.Getenv("GATEWAY_API_KEY"),
	}
}

func getEnv(key, fallback string) string {
	if val := os.Getenv(key); val != "" {
		return val
	}
	return fallback
}
