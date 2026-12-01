package scheduler

import (
	"container/heap"
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"time"

	"inferencegate/gateway/internal/telemetry"
)

type SchedulingPolicy string

const (
	PolicyFIFO          SchedulingPolicy = "fifo"
	PolicyDeadlineAware SchedulingPolicy = "deadline_aware"
)

type Task struct {
	ID        string
	Priority  int
	Deadline  time.Time
	CreatedAt time.Time
	Ctx       context.Context
	Execute   func(ctx context.Context) error
	Done      chan error
	index     int
}

type PriorityQueue []*Task

func (pq PriorityQueue) Len() int { return len(pq) }

func (pq PriorityQueue) Less(i, j int) bool {
	// Earliest deadline first; tie-break on Priority then CreatedAt
	if !pq[i].Deadline.IsZero() && !pq[j].Deadline.IsZero() {
		if !pq[i].Deadline.Equal(pq[j].Deadline) {
			return pq[i].Deadline.Before(pq[j].Deadline)
		}
	}
	if pq[i].Priority != pq[j].Priority {
		return pq[i].Priority > pq[j].Priority // Higher priority first
	}
	return pq[i].CreatedAt.Before(pq[j].CreatedAt)
}

func (pq PriorityQueue) Swap(i, j int) {
	pq[i], pq[j] = pq[j], pq[i]
	pq[i].index = i
	pq[j].index = j
}

func (pq *PriorityQueue) Push(x interface{}) {
	n := len(*pq)
	item := x.(*Task)
	item.index = n
	*pq = append(*pq, item)
}

func (pq *PriorityQueue) Pop() interface{} {
	old := *pq
	n := len(old)
	item := old[n-1]
	old[n-1] = nil
	item.index = -1
	*pq = old[0 : n-1]
	return item
}

type InferenceScheduler struct {
	policy         SchedulingPolicy
	maxConcurrency int
	maxQueueSize   int
	queue          PriorityQueue
	fifoQueue      chan *Task
	mu             sync.Mutex
	cond           *sync.Cond
	activeSlots    chan struct{}
	stopped        int32
}

func NewInferenceScheduler(policy SchedulingPolicy, maxConcurrency int, maxQueueSize int) *InferenceScheduler {
	s := &InferenceScheduler{
		policy:         policy,
		maxConcurrency: maxConcurrency,
		maxQueueSize:   maxQueueSize,
		queue:          make(PriorityQueue, 0),
		fifoQueue:      make(chan *Task, maxQueueSize),
		activeSlots:    make(chan struct{}, maxConcurrency),
	}
	s.cond = sync.NewCond(&s.mu)

	if policy == PolicyDeadlineAware {
		heap.Init(&s.queue)
		go s.dispatchLoop()
	}

	return s
}

func (s *InferenceScheduler) Submit(ctx context.Context, task *Task) error {
	if atomic.LoadInt32(&s.stopped) == 1 {
		return errors.New("scheduler is stopped")
	}

	task.Done = make(chan error, 1)
	if task.CreatedAt.IsZero() {
		task.CreatedAt = time.Now()
	}
	if task.Ctx == nil {
		task.Ctx = ctx
	}

	if s.policy == PolicyFIFO {
		telemetry.GlobalMetrics.CurrentQueueDepth = int64(len(s.fifoQueue))
		select {
		case s.fifoQueue <- task:
			telemetry.GlobalMetrics.CurrentQueueDepth = int64(len(s.fifoQueue))
		default:
			telemetry.GlobalMetrics.RecordAdmissionRejection()
			return errors.New("scheduler queue full: backpressure applied (503 Service Unavailable)")
		}

		select {
		case s.activeSlots <- struct{}{}:
			atomic.AddInt64(&telemetry.GlobalMetrics.ActiveRequests, 1)
			defer func() {
				<-s.activeSlots
				atomic.AddInt64(&telemetry.GlobalMetrics.ActiveRequests, -1)
			}()

			t := <-s.fifoQueue
			telemetry.GlobalMetrics.CurrentQueueDepth = int64(len(s.fifoQueue))
			return t.Execute(ctx)
		case <-ctx.Done():
			return ctx.Err()
		}
	} else {
		// Deadline-aware priority queue
		s.mu.Lock()
		if len(s.queue) >= s.maxQueueSize {
			s.mu.Unlock()
			telemetry.GlobalMetrics.RecordAdmissionRejection()
			return errors.New("scheduler priority queue full: backpressure applied (503 Service Unavailable)")
		}

		heap.Push(&s.queue, task)
		telemetry.GlobalMetrics.CurrentQueueDepth = int64(len(s.queue))
		s.cond.Signal()
		s.mu.Unlock()

		select {
		case err := <-task.Done:
			return err
		case <-ctx.Done():
			// Context canceled: remove from queue if still pending
			s.mu.Lock()
			if task.index >= 0 && task.index < len(s.queue) {
				heap.Remove(&s.queue, task.index)
				telemetry.GlobalMetrics.CurrentQueueDepth = int64(len(s.queue))
			}
			s.mu.Unlock()
			return ctx.Err()
		}
	}
}

func (s *InferenceScheduler) dispatchLoop() {
	for atomic.LoadInt32(&s.stopped) == 0 {
		s.mu.Lock()
		for len(s.queue) == 0 && atomic.LoadInt32(&s.stopped) == 0 {
			s.cond.Wait()
		}
		if atomic.LoadInt32(&s.stopped) == 1 {
			s.mu.Unlock()
			return
		}

		task := heap.Pop(&s.queue).(*Task)
		telemetry.GlobalMetrics.CurrentQueueDepth = int64(len(s.queue))
		s.mu.Unlock()

		s.activeSlots <- struct{}{}
		atomic.AddInt64(&telemetry.GlobalMetrics.ActiveRequests, 1)

		go func(t *Task) {
			defer func() {
				<-s.activeSlots
				atomic.AddInt64(&telemetry.GlobalMetrics.ActiveRequests, -1)
			}()

			// Check deadline expiration before executing
			if !t.Deadline.IsZero() && time.Now().After(t.Deadline) {
				telemetry.GlobalMetrics.RecordConstraintViolation()
				t.Done <- errors.New("request deadline exceeded while queued")
				return
			}

			execCtx := t.Ctx
			if execCtx == nil {
				execCtx = context.Background()
			}
			err := t.Execute(execCtx)
			t.Done <- err
		}(task)
	}
}

func (s *InferenceScheduler) Stop() {
	atomic.StoreInt32(&s.stopped, 1)
	s.cond.Broadcast()
}
