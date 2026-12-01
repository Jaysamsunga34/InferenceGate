package main

import (
	"context"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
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
	log.Printf("[InferenceGate Gateway] Starting on :%d...", cfg.Port)

	adm := admission.NewAdmissionController(cfg.RateLimitRPS, cfg.RateLimitBurst)
	prov := providers.NewInferenceClient(cfg.InferenceBackendURL)
	rtr := routing.NewRouterClient(cfg.MLRouterURL)
	sched := scheduler.NewInferenceScheduler(scheduler.PolicyDeadlineAware, cfg.MaxConcurrentReqs, cfg.MaxQueueSize)

	handler := api.NewGatewayHandler(cfg, adm, prov, rtr, sched)

	mux := http.NewServeMux()

	// OpenAI-compatible endpoints
	mux.HandleFunc("/v1/chat/completions", corsMiddleware(handler.HandleChatCompletions))
	mux.HandleFunc("/v1/models", corsMiddleware(handler.HandleListModels))

	// Operational and telemetry endpoints
	mux.HandleFunc("/health", corsMiddleware(handler.HandleHealth))
	mux.HandleFunc("/ready", corsMiddleware(handler.HandleReady))
	mux.Handle("/metrics", telemetry.GlobalMetrics)

	// InferenceGate platform APIs
	mux.HandleFunc("/api/v1/route/preview", corsMiddleware(handler.HandleRoutePreview))
	mux.HandleFunc("/api/v1/requests", corsMiddleware(handler.HandleRequestsAudit))
	mux.HandleFunc("/api/v1/system/resources", corsMiddleware(func(w http.ResponseWriter, r *http.Request) {
		// Proxy to inference backend
		resp, err := http.Get(fmt.Sprintf("%s/v1/resources", cfg.InferenceBackendURL))
		if err != nil {
			http.Error(w, fmt.Sprintf("Failed to get resources: %v", err), http.StatusServiceUnavailable)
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
		Addr:         fmt.Sprintf(":%d", cfg.Port),
		Handler:      mux,
		ReadTimeout:  120 * time.Second,
		WriteTimeout: 120 * time.Second,
	}

	go func() {
		if err := server.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("[InferenceGate Gateway] Server failed: %v", err)
		}
	}()

	log.Printf("[InferenceGate Gateway] Listening on http://127.0.0.1:%d", cfg.Port)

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

func corsMiddleware(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-InferenceGate-Strategy")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusOK)
			return
		}
		next(w, r)
	}
}
