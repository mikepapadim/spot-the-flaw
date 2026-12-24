package demo.flaw;

import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Consumer;

import ai.beestream.jitnn.onnx.OnnxModel;
import ai.beestream.jitnn.onnx.OnnxModel.Graph;
import ai.beestream.jitnn.onnx.OnnxModel.TensorData;

/** The network: DINOv2 Small, as Meta trained it and others exported it. Downloaded once. */
final class Model {

    static final int PATCH = 14; // the network looks at squares of 14 x 14 dots
    private static final URI FROM = URI.create("https://huggingface.co/onnx-community/dinov2-small/resolve/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model.onnx");
    private static final String SHA256 = "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a";
    private static final long SIZE = 88_532_934;

    private Model() {
    }

    /** @param progress hears how much of the file is there, from 0 to 1 */
    static Path download(Consumer<Double> progress) throws IOException, InterruptedException {
        String folder = System.getenv().getOrDefault("MODEL_FOLDER", Path.of(System.getProperty("user.home"), ".cache", "spot-the-flaw").toString());
        Path file = Path.of(folder, "dinov2-small.onnx");
        if (Files.exists(file) && Files.size(file) == SIZE) {
            return file;
        }
        Files.createDirectories(file.getParent());
        Path part = file.resolveSibling(file.getFileName() + ".part");
        long have = Files.exists(part) ? Files.size(part) : 0;
        if (have >= SIZE) {
            Files.delete(part);
            have = 0;
        }
        try (var client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build()) {
            var request = HttpRequest.newBuilder(FROM).header("Range", "bytes=" + have + "-").build();
            var response = client.send(request, HttpResponse.BodyHandlers.ofInputStream());
            if (response.statusCode() != 206 && response.statusCode() != 200) {
                throw new IOException("the network could not be downloaded: HTTP " + response.statusCode());
            }
            have = response.statusCode() == 206 ? have : 0;
            try (InputStream in = response.body();
                    var out = Files.newOutputStream(part, StandardOpenOption.CREATE, have > 0 ? StandardOpenOption.APPEND : StandardOpenOption.TRUNCATE_EXISTING)) {
                var buffer = new byte[1 << 16];
                for (int n = in.read(buffer); n >= 0; n = in.read(buffer)) {
                    out.write(buffer, 0, n);
                    have += n;
                    progress.accept((double) have / SIZE);
                }
            }
        }
        if (!SHA256.equals(sha256(part))) {
            Files.delete(part);
            throw new IOException("the download of the network is damaged; start again");
        }
        Files.move(part, file, StandardCopyOption.REPLACE_EXISTING);
        return file;
    }

    private static String sha256(Path file) throws IOException {
        try (var in = Files.newInputStream(file)) {
            var digest = MessageDigest.getInstance("SHA-256");
            var buffer = new byte[1 << 16];
            for (int n = in.read(buffer); n >= 0; n = in.read(buffer)) {
                digest.update(buffer, 0, n);
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    // tag::model[]
    /**
     * The network has learned where each of its 37 x 37 squares is. A picture of another size needs that map in another size. The
     * exported file does this in every run, with a cubic resize that jitNN does not have; here it is done once, before the first.
     */
    static OnnxModel fit(OnnxModel model, int width, int height) {
        Graph graph = model.graph();
        var nodes = new ArrayList<>(graph.nodes());
        var weights = new LinkedHashMap<>(graph.initializers());
        var resize = nodes.stream().filter(node -> node.opType().equals("Resize") && node.attrString("mode", "").equals("cubic")).findFirst().orElseThrow();
        TensorData places = weights.get(resize.input(0)); // 1 x 384 x 37 x 37
        String result = resize.outputs().getFirst();
        weights.put(result, cubic(result, places, width / PATCH, height / PATCH));
        nodes.remove(resize);
        return OnnxModel.of(new Graph(graph.name(), nodes, weights, graph.inputs(), graph.outputs()), Map.of("", model.opset("")));
    }

    private static TensorData cubic(String name, TensorData from, int width, int height) {
        int planes = (int) from.dims()[1];
        int side = (int) from.dims()[2];
        float[] values = from.floats();
        var to = ByteBuffer.allocateDirect(4 * planes * width * height).order(ByteOrder.LITTLE_ENDIAN);
        for (int plane = 0; plane < planes; plane++) {
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    double v = (y + 0.5) * side / height - 0.5;
                    double u = (x + 0.5) * side / width - 0.5;
                    int top = (int) Math.floor(v);
                    int left = (int) Math.floor(u);
                    double sum = 0;
                    for (int j = top - 1; j <= top + 2; j++) {
                        for (int i = left - 1; i <= left + 2; i++) {
                            sum += share(v - j) * share(u - i) * values[(plane * side + Math.clamp(j, 0, side - 1)) * side + Math.clamp(i, 0, side - 1)];
                        }
                    }
                    to.putFloat((float) sum);
                }
            }
        }
        return new TensorData(name, new long[] {1, planes, height, width}, OnnxModel.FLOAT, to.flip().order(ByteOrder.LITTLE_ENDIAN));
    }
    // end::model[]

    /** How much a value counts at some distance: cubic convolution, as in PyTorch. */
    private static double share(double distance) {
        double d = Math.abs(distance);
        double a = -0.75;
        return d < 1 ? ((a + 2) * d - (a + 3)) * d * d + 1 : d < 2 ? a * (((d - 5) * d + 8) * d - 4) : 0;
    }
}
