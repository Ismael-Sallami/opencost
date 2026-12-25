package aggregator

import (
	"math"
	"sort"
	"sync"
	"time"
)

// HistogramOverTime returns a factory for an aggregator that keeps, for one
// window, the average and a fixed set of cumulative bucket counts of the
// values it receives, like a Prometheus histogram with the given upper bounds.
//
// Updates with the same timestamp are added together first, as
// AverageOverTime does, so a container with two GPUs is counted once per
// scrape with the sum of both. Each scrape is then one sample. NaN and
// infinite values are ignored, so if one of several series with the same
// timestamp is NaN, the sample holds the sum of the others.
//
// Value returns, in this order: the average over the window, the number of
// samples, and for each upper bound in ascending order the number of samples
// less than or equal to it. Samples above the last bound only count towards
// the total. The size does not depend on the number of samples, and two
// windows combine into one by adding their counts and weighting their
// averages by their sample counts. For a ratio such as GPU engine activity,
// and a threshold that is one of the bounds, the share of samples above it is
// 1 - count(le=threshold) / samples, which is the share of time when scrapes
// are evenly spaced.
func HistogramOverTime(upperBounds ...float64) MetricAggregatorFactory {
	bounds := make([]float64, 0, len(upperBounds))
	for _, b := range upperBounds {
		if !math.IsNaN(b) && !math.IsInf(b, 0) {
			bounds = append(bounds, b)
		}
	}
	sort.Float64s(bounds)
	bounds = dedupSorted(bounds)

	return func(labelValues []string) MetricAggregator {
		return &histogramOverTimeAggregator{
			labelValues: labelValues,
			bounds:      bounds,
			counts:      make([]uint64, len(bounds)),
		}
	}
}

type histogramOverTimeAggregator struct {
	lock        sync.Mutex
	labelValues []string
	bounds      []float64

	// committed samples, one per timestamp
	total  float64
	count  uint64
	counts []uint64

	// the sample being built from updates with the current timestamp
	currentTime  *time.Time
	currentValue float64
}

func (a *histogramOverTimeAggregator) AdditionInfo() map[string]string {
	return nil
}

func (a *histogramOverTimeAggregator) LabelValues() []string {
	return a.labelValues
}

func (a *histogramOverTimeAggregator) Update(value float64, timestamp time.Time, additionalInfo map[string]string) {
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return
	}
	a.lock.Lock()
	defer a.lock.Unlock()

	if a.currentTime != nil && timestamp.Equal(*a.currentTime) {
		a.currentValue += value
		return
	}
	if a.currentTime != nil {
		a.commit(a.currentValue)
	}
	a.currentTime = &timestamp
	a.currentValue = value
}

// commit adds one sample to the committed totals.
func (a *histogramOverTimeAggregator) commit(sample float64) {
	a.total += sample
	a.count++
	for i, b := range a.bounds {
		if sample <= b {
			a.counts[i]++
		}
	}
}

func (a *histogramOverTimeAggregator) Value() []MetricValue {
	a.lock.Lock()
	defer a.lock.Unlock()

	total := a.total
	count := a.count
	counts := make([]uint64, len(a.counts))
	copy(counts, a.counts)
	// include the sample of the current timestamp without committing it, so
	// later updates with the same timestamp still add to it
	if a.currentTime != nil {
		total += a.currentValue
		count++
		for i, b := range a.bounds {
			if a.currentValue <= b {
				counts[i]++
			}
		}
	}

	values := make([]MetricValue, 0, 2+len(counts))
	avg := 0.0
	if count > 0 {
		avg = total / float64(count)
	}
	values = append(values, MetricValue{Value: avg}, MetricValue{Value: float64(count)})
	for _, c := range counts {
		values = append(values, MetricValue{Value: float64(c)})
	}
	return values
}

// dedupSorted removes repeated values from a sorted slice.
func dedupSorted(s []float64) []float64 {
	if len(s) < 2 {
		return s
	}
	out := s[:1]
	for _, v := range s[1:] {
		if v != out[len(out)-1] {
			out = append(out, v)
		}
	}
	return out
}
