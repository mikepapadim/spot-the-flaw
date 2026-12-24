package demo.flaw;

/** Finds the three directions in which squares differ most (principal components). They become red, green and blue. */
final class Tints {

    private static final int SAMPLE = 3000; // squares are enough

    private Tints() {
    }

    /** @param before the axes so far: a good start, and it keeps the colours from jumping @return 384 x 3 numbers */
    static float[] axes(float[] numbers, int rows, float[] before) {
        int n = Eye.NUMBERS;
        int step = Math.max(1, rows / SAMPLE);
        var mean = new double[n];
        int count = 0;
        for (int row = 0; row < rows; row += step, count++) {
            for (int i = 0; i < n; i++) {
                mean[i] += numbers[row * n + i];
            }
        }
        var spread = new double[n][n];
        for (int row = 0; row < rows; row += step) {
            for (int i = 0; i < n; i++) {
                double a = numbers[row * n + i] - mean[i] / count;
                for (int j = 0; j <= i; j++) {
                    spread[i][j] += a * (numbers[row * n + j] - mean[j] / count);
                }
            }
        }
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < i; j++) {
                spread[j][i] = spread[i][j];
            }
        }
        var axes = new double[3][n];
        for (int k = 0; k < 3; k++) {
            for (int i = 0; i < n; i++) {
                axes[k][i] = before[i * 3 + k] + 1e-3 * Math.sin(1 + i * (k + 1.7));
            }
        }
        for (int turn = 0; turn < 30; turn++) { // multiply and make upright again: the longest directions win
            for (int k = 0; k < 3; k++) {
                var next = new double[n];
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < n; j++) {
                        next[i] += spread[i][j] * axes[k][j];
                    }
                }
                for (int other = 0; other < k; other++) {
                    double along = 0;
                    for (int i = 0; i < n; i++) {
                        along += next[i] * axes[other][i];
                    }
                    for (int i = 0; i < n; i++) {
                        next[i] -= along * axes[other][i];
                    }
                }
                double length = 0;
                for (double value : next) {
                    length += value * value;
                }
                length = Math.sqrt(length) + 1e-12;
                for (int i = 0; i < n; i++) {
                    axes[k][i] = next[i] / length;
                }
            }
        }
        var result = new float[3 * n];
        for (int k = 0; k < 3; k++) {
            for (int i = 0; i < n; i++) {
                result[i * 3 + k] = (float) axes[k][i];
            }
        }
        return result;
    }
}
