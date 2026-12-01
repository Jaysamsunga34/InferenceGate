package main

import (
	"context"
	"crypto/subtle"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"inferencegate/gateway/internal/admission"
	"inferencegate/gateway/internal/api"
	"inferencegate/gateway/internal/config"
	"inferencegate/gateway/internal/providers"
	"inferencegate/gateway/internal/routing"
	"inferencegate/gateway/internal/scheduler"
	"inferencegate/gateway/internal/telemetry"
)

func main() {
	cfg := config.LoadConfig()
	bindHost := os.Getenv("BIND_HOST")
	if bindHost == "" {
		bindHost = "127.0.0.1"
	}
	listenAddr := fmt.Sprintf("%s:%d", bindHost, cfg.Port)
	log.Printf("[InferenceGate Gateway] Starting on %s (auth=%v)...", listenAddr, cfg.EnableAuth)

	adm := admission.NewAdmissionController(cfg.RateLimitRPS, cfg.RateLimitBurst)
	prov := providers.NewInferenceClient(cfg.InferenceBackendURL)
	rtr := routing.NewRouterClient(cfg.MLRouterURL)
	sched := scheduler.NewInferenceScheduler(scheduler.PolicyDeadlineAware, cfg.MaxConcurrentReqs, cfg.MaxQueueSize)

	handler := api.NewGatewayHandler(cfg, adm, prov, rtr, sched)

	mux := http.NewServeMux()
	protect := func(next http.HandlerFunc) http.HandlerFunc {
		return corsMiddleware(authMiddleware(cfg, next))
	}

	// OpenAI-compatible endpoints
	mux.HandleFunc("/v1/chat/completions", protect(handler.HandleChatCompletions))
	mux.HandleFunc("/v1/models", protect(handler.HandleListModels))

	// Operational and telemetry endpoints
	mux.HandleFunc("/health", corsMiddleware(handler.HandleHealth))
	mux.HandleFunc("/ready", corsMiddleware(handler.HandleReady))
	mux.Handle("/metrics", authMiddleware(cfg, telemetry.GlobalMetrics.ServeHTTP))

	// InferenceGate platform APIs
	mux.HandleFunc("/api/v1/route/preview", protect(handler.HandleRoutePreview))
	mux.HandleFunc("/api/v1/requests", protect(handler.HandleRequestsAudit))
	mux.HandleFunc("/api/v1/system/resources", protect(func(w http.ResponseWriter, r *http.Request) {
		resp, err := http.Get(fmt.Sprintf("%s/v1/resources", cfg.InferenceBackendURL))
		if err != nil {
			http.Error(w, "Inference backend unavailable", http.StatusServiceUnavailable)
			return
		}
		defer resp.Body.Close()
		w.Header().Set("Content-Type", "application/json")
		io.Copy(w, resp.Body)
	}))

	// Serve Static Dashboard & Experiment Figures
	dashboardDir := os.Getenv("DASHBOARD_DIR")
	if dashboardDir == "" {
		dashboardDir = "./dashboard/public"
		if _, err := os.Stat(dashboardDir); os.IsNotExist(err) {
			dashboardDir = "../dashboard/public"
		}
	}
	figuresDir := os.Getenv("FIGURES_DIR")
	if figuresDir == "" {
		figuresDir = "./experiments/figures"
		if _, err := os.Stat(figuresDir); os.IsNotExist(err) {
			figuresDir = "../experiments/figures"
		}
	}
	mux.Handle("/figures/", http.StripPrefix("/figures/", http.FileServer(http.Dir(figuresDir))))
	mux.Handle("/dashboard/", http.StripPrefix("/dashboard/", http.FileServer(http.Dir(dashboardDir))))
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/" || r.URL.Path == "/index.html" || r.URL.Path == "/app.js" {
			http.FileServer(http.Dir(dashboardDir)).ServeHTTP(w, r)
			return
		}
		http.NotFound(w, r)
	})

	server := &http.Server{
		Addr:              listenAddr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       120 * time.Second,
		WriteTimeout:      120 * time.Second,
	}

	go func() {
		if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("[InferenceGate Gateway] Server failed: %v", err)
		}
	}()

	log.Printf("[InferenceGate Gateway] Listening on http://%s", listenAddr)

	// Graceful shutdown
	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)
	<-quit

	log.Println("[InferenceGate Gateway] Shutting down gracefully...")
	sched.Stop()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := server.Shutdown(ctx); err != nil {
		log.Printf("[InferenceGate Gateway] Shutdown error: %v", err)
	}
	log.Println("[InferenceGate Gateway] Server exited cleanly.")
}

func authMiddleware(cfg *config.Config, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !cfg.EnableAuth || r.Method == http.MethodOptions {
			next(w, r)
			return
		}
		authHeader := r.Header.Get("Authorization")
		token := strings.TrimPrefix(authHeader, "Bearer ")
		if authHeader == "" || token == authHeader ||
			subtle.ConstantTimeCompare([]byte(token), []byte(cfg.APIKey)) != 1 {
			w.Header().Set("Content-Type", "application/json")
			http.Error(w, `{"error":{"message":"unauthorized","type":"auth_error"}}`, http.StatusUnauthorized)
			return
		}
		next(w, r)
	}
}

func corsMiddleware(next http.HandlerFunc) http.HandlerFunc {
	allowOrigin := os.Getenv("CORS_ALLOW_ORIGIN")
	if allowOrigin == "" {
		allowOrigin = "http://localhost:8080"
	}
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", allowOrigin)
		w.Header().Set("Vary", "Origin")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-InferenceGate-Strategy")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusOK)
			return
		}
		next(w, r)
	}
}
