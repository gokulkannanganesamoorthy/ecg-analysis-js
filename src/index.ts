import FFT from 'fft.js';

export interface Peak {
    timestamp: number;
    value: number;
}

export type IntervalClassification = 'Short' | 'Normal' | 'Long' | 'Very Long';

export interface RRInterval {
    startT: number;
    endT: number;
    durationMs: number;
    classification: IntervalClassification;
}

export interface HRVMetrics {
    meanNN: number;
    sdnn: number;
    rmssd: number;
    lf: number;
    hf: number;
    lfhfRatio: number;
}

export interface ECGAnalysisResult {
    peaks: Peak[];
    intervals: RRInterval[];
    hrv: HRVMetrics | null;
}

export class ECGAnalyzer {
    
    /**
     * Analyzes raw ECG data (timestamp, value) to extract peaks, intervals, and HRV metrics.
     * @param data Array of objects containing {timestamp, value}
     * @param threshold Minimum amplitude to be considered an R-Peak
     */
    public analyze(data: {timestamp: number, value: number}[], threshold: number = 300): ECGAnalysisResult {
        if (data.length < 5) return { peaks: [], intervals: [], hrv: null };

        // 1. Detect R-Peaks
        const peaks: Peak[] = [];
        let lastPeakTime = 0;

        for (let i = 1; i < data.length - 1; i++) {
            const prev = data[i - 1].value;
            const curr = data[i].value;
            const next = data[i + 1].value;

            if (curr > prev && curr > next && curr > threshold) {
                // Debounce (max ~200 BPM)
                if (data[i].timestamp - lastPeakTime > 300) {
                    peaks.push({ timestamp: data[i].timestamp, value: curr });
                    lastPeakTime = data[i].timestamp;
                }
            }
        }

        // 2. Calculate RR-Intervals and Classify them
        const intervals: RRInterval[] = [];
        let rriRaw: number[] = [];
        for (let i = 1; i < peaks.length; i++) {
            const durationMs = peaks[i].timestamp - peaks[i - 1].timestamp;
            // Filter extreme ectopic beats
            if (durationMs > 300 && durationMs < 2000) {
                rriRaw.push(durationMs);
            }
        }

        const medianRR = this.calculateMedian(rriRaw);

        for (let i = 1; i < peaks.length; i++) {
            const durationMs = peaks[i].timestamp - peaks[i - 1].timestamp;
            if (durationMs > 300 && durationMs < 2000) {
                intervals.push({
                    startT: peaks[i - 1].timestamp,
                    endT: peaks[i].timestamp,
                    durationMs,
                    classification: this.classifyInterval(durationMs, medianRR)
                });
            }
        }

        // 3. Calculate HRV
        const hrv = this.calculateHRV(rriRaw, peaks.map(p => p.timestamp));

        return { peaks, intervals, hrv };
    }

    private classifyInterval(duration: number, medianRR: number): IntervalClassification {
        if (medianRR === 0) return 'Normal';
        const ratio = duration / medianRR;
        
        // Similar to Arrhythmia monitor classification
        if (ratio < 0.85) return 'Short';
        if (ratio > 1.4) return 'Very Long';
        if (ratio > 1.15) return 'Long';
        return 'Normal';
    }

    private calculateMedian(values: number[]): number {
        if (values.length === 0) return 0;
        const sorted = [...values].sort((a, b) => a - b);
        const mid = Math.floor(sorted.length / 2);
        return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    }

    private calculateHRV(rriList: number[], timestamps: number[]): HRVMetrics | null {
        if (rriList.length < 5) return null;

        // Time-Domain
        const meanNN = rriList.reduce((a, b) => a + b, 0) / rriList.length;
        
        let sqDiffSum = 0;
        let rriSqSum = 0;
        for (let i = 0; i < rriList.length; i++) {
            rriSqSum += Math.pow(rriList[i] - meanNN, 2);
            if (i > 0) {
                sqDiffSum += Math.pow(rriList[i] - rriList[i-1], 2);
            }
        }
        const sdnn = Math.sqrt(rriSqSum / rriList.length);
        const rmssd = Math.sqrt(sqDiffSum / (rriList.length - 1));

        // Frequency-Domain (Requires evenly spaced data)
        const fs = 4;
        const intervalMs = 1000 / fs;
        const startT = timestamps[0];
        const endT = timestamps[timestamps.length - 1];
        const resampledRRI: number[] = [];
        
        let t = startT;
        let idx = 0;
        while (t <= endT && idx < rriList.length - 1) {
            if (t >= timestamps[idx] && t < timestamps[idx + 1]) {
                const t0 = timestamps[idx];
                const t1 = timestamps[idx + 1];
                const y0 = rriList[idx];
                const y1 = rriList[idx + 1];
                const val = y0 + (y1 - y0) * ((t - t0) / (t1 - t0));
                resampledRRI.push(val - meanNN);
                t += intervalMs;
            } else {
                idx++;
            }
        }

        const fftSize = 256; 
        const padded = new Array(fftSize).fill(0);
        for (let i = 0; i < Math.min(resampledRRI.length, fftSize); i++) {
            padded[i] = resampledRRI[i];
        }

        const f = new FFT(fftSize);
        const out = f.createComplexArray();
        f.realTransform(out, padded);
        f.completeSpectrum(out);
        
        const psd = [];
        for (let i = 0; i < fftSize / 2; i++) {
            const real = out[2 * i];
            const imag = out[2 * i + 1];
            psd.push((real * real + imag * imag) / fftSize);
        }

        const freqRes = fs / fftSize;
        
        let lf = 0;
        const lfStart = Math.ceil(0.04 / freqRes);
        const lfEnd = Math.floor(0.15 / freqRes);
        for (let i = lfStart; i <= lfEnd; i++) lf += psd[i];
        
        let hf = 0;
        const hfStart = Math.ceil(0.15 / freqRes);
        const hfEnd = Math.floor(0.4 / freqRes);
        for (let i = hfStart; i <= hfEnd; i++) hf += psd[i];

        const lfhfRatio = hf > 0 ? lf / hf : 0;

        return { meanNN, sdnn, rmssd, lf, hf, lfhfRatio };
    }
}
