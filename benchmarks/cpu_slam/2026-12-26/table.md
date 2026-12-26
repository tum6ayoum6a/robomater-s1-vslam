| Algorithm | Resolution | Mode | Runs | Mean call ms | P95 ms | CPU %¹ | Tracking² |
|---|---|---|---:|---:|---:|---:|---:|
| stella | 640x360 | paced | 3 | 10.59 | 12.97 | 37 | 99.3% |
| stella | 640x360 | throughput | 3 | 7.86 | 8.73 | 114 | 99.3% |
| stella | 1280x720 | paced | 3 | 17.85 | 20.02 | 59 | 99.3% |
| stella | 1280x720 | throughput | 3 | 17.25 | 19.23 | 109 | 99.3% |
| orb3 | 640x360 | paced | 3 | 14.87 | 20.51 | 142 | 100.0% |
| orb3 | 640x360 | throughput | 3 | 12.29 | 20.49 | 192 | 100.0% |
| orb3 | 1280x720 | paced | 3 | 24.69 | 33.94 | 180 | 100.0% |
| orb3 | 1280x720 | throughput | 3 | 23.22 | 32.02 | 206 | 100.0% |

¹ 100% = one logical CPU fully busy. Values are medians across repetitions.
² Fraction of frames in Tracking after first successful initialization.

See summary.json for maximum latency, startup, shutdown drain, input RAM and trajectory diagnostics.
