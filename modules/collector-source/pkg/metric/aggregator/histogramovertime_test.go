package aggregator

import (
	"math"
	"testing"
	"time"
)

func histValues(t *testing.T, a MetricAggregator) []float64 {
	t.Helper()
	vs := a.Value()
	out := make([]float64, len(vs))
	for i, v := range vs {
		if v.Timestamp != nil {
			t.Errorf("value %d has a timestamp, want nil", i)
		}
		out[i] = v.Value
	}
	return out
}

func assertFloats(t *testing.T, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > 1e-9 {
			t.Fatalf("got %v, want %v", got, want)
		}
	}
}

func TestHistogramOverTime_Value(t *testing.T) {
	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	at := func(s int) time.Time { return t0.Add(time.Duration(s) * time.Second) }
	type update struct {
		value float64
		ts    time.Time
	}
	tests := map[string]struct {
		bounds  []float64
		updates []update
		want    []float64 // avg, count, cumulative counts
	}{
		"no update": {
			bounds: []float64{0.5, 1},
			want:   []float64{0, 0, 0, 0},
		},
		"no bounds": {
			updates: []update{{0.2, at(0)}, {0.6, at(30)}},
			want:    []float64{0.4, 2},
		},
		"cumulative buckets": {
			bounds:  []float64{0.25, 0.5, 1},
			updates: []update{{0.1, at(0)}, {0.5, at(30)}, {0.7, at(60)}, {1, at(90)}},
			want:    []float64{0.575, 4, 1, 2, 4},
		},
		"above the last bound counts only in the total": {
			bounds:  []float64{1},
			updates: []update{{0.5, at(0)}, {1.5, at(30)}},
			want:    []float64{1, 2, 1},
		},
		"same timestamp is one sample with the sum": {
			bounds:  []float64{0.5, 1, 2},
			updates: []update{{0.4, at(0)}, {0.4, at(0)}, {0.2, at(30)}},
			want:    []float64{0.5, 2, 1, 2, 2},
		},
		"NaN and Inf are ignored": {
			bounds:  []float64{0.5},
			updates: []update{{math.NaN(), at(0)}, {0.2, at(0)}, {math.Inf(1), at(30)}, {0.8, at(60)}},
			want:    []float64{0.5, 2, 1},
		},
		"bounds are sorted and deduplicated": {
			bounds:  []float64{1, 0.5, math.NaN(), 0.5, math.Inf(1)},
			updates: []update{{0.3, at(0)}, {0.9, at(30)}},
			want:    []float64{0.6, 2, 1, 2},
		},
	}
	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			a := HistogramOverTime(tt.bounds...)(nil)
			for _, u := range tt.updates {
				a.Update(u.value, u.ts, nil)
			}
			assertFloats(t, histValues(t, a), tt.want)
		})
	}
}

// Value must not commit the sample of the current timestamp: updates that
// arrive later with the same timestamp still belong to it.
func TestHistogramOverTime_ValueDoesNotCommit(t *testing.T) {
	ts := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	a := HistogramOverTime(0.5, 1)(nil)
	a.Update(0.4, ts, nil)
	assertFloats(t, histValues(t, a), []float64{0.4, 1, 1, 1})
	a.Update(0.4, ts, nil)
	assertFloats(t, histValues(t, a), []float64{0.8, 1, 0, 1})
}

// Two consecutive windows combine into one: counts add up and the averages
// are weighted by their sample counts.
func TestHistogramOverTime_WindowsCombineExactly(t *testing.T) {
	bounds := []float64{0.1, 0.25, 0.5, 0.75, 0.9, 1}
	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	sample := func(i int) float64 { return math.Mod(float64(i)*0.37, 1) }

	whole := HistogramOverTime(bounds...)(nil)
	first := HistogramOverTime(bounds...)(nil)
	second := HistogramOverTime(bounds...)(nil)
	for i := 0; i < 1200; i++ {
		ts := t0.Add(time.Duration(i) * time.Second)
		whole.Update(sample(i), ts, nil)
		if i < 600 {
			first.Update(sample(i), ts, nil)
		} else {
			second.Update(sample(i), ts, nil)
		}
	}
	w, a, b := histValues(t, whole), histValues(t, first), histValues(t, second)
	combined := make([]float64, len(w))
	combined[0] = (a[0]*a[1] + b[0]*b[1]) / (a[1] + b[1])
	for i := 1; i < len(w); i++ {
		combined[i] = a[i] + b[i]
	}
	assertFloats(t, combined, w)
}

// A GPU busy for 5 s out of every 15 s, read once per second for 10 minutes:
// the average is 1/3 and so is the share of time above 0.5. A second GPU with
// the same average and the same maximum (one spike to 1, then just under 1/3)
// is above 0.5 for 1/600 of the time, which an average and a maximum alone
// cannot tell apart.
func TestHistogramOverTime_BusyShare(t *testing.T) {
	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	bursty := HistogramOverTime(0.5)(nil)
	steady := HistogramOverTime(0.5)(nil)
	for i := 0; i < 600; i++ {
		ts := t0.Add(time.Duration(i) * time.Second)
		v := 0.0
		if i%15 < 5 {
			v = 1
		}
		bursty.Update(v, ts, nil)
		s := 199.0 / 599
		if i == 0 {
			s = 1
		}
		steady.Update(s, ts, nil)
	}
	b, s := histValues(t, bursty), histValues(t, steady)
	busyShare := func(v []float64) float64 { return 1 - v[2]/v[1] }
	if math.Abs(b[0]-1.0/3) > 1e-9 || math.Abs(s[0]-1.0/3) > 1e-9 {
		t.Fatalf("averages = %v and %v, want 1/3", b[0], s[0])
	}
	if math.Abs(busyShare(b)-1.0/3) > 1e-9 || math.Abs(busyShare(s)-1.0/600) > 1e-9 {
		t.Fatalf("busy shares = %v and %v, want 1/3 and 1/600", busyShare(b), busyShare(s))
	}
}

func TestHistogramOverTime_LabelValues(t *testing.T) {
	a := HistogramOverTime(1)([]string{"ns", "pod"})
	if got := a.LabelValues(); len(got) != 2 || got[0] != "ns" || got[1] != "pod" {
		t.Errorf("LabelValues() = %v", got)
	}
	if a.AdditionInfo() != nil {
		t.Errorf("AdditionInfo() should be nil")
	}
}
