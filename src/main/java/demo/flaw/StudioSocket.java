package demo.flaw;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import io.quarkus.websockets.next.OnBinaryMessage;
import io.quarkus.websockets.next.OnClose;
import io.quarkus.websockets.next.OnOpen;
import io.quarkus.websockets.next.OnTextMessage;
import io.quarkus.websockets.next.WebSocket;
import io.quarkus.websockets.next.WebSocketConnection;
import io.vertx.core.buffer.Buffer;
import jakarta.inject.Inject;

/** Pictures in, verdicts out. Each page has an inspector of its own. */
@WebSocket(path = "/line")
public class StudioSocket {

    private static final Map<String, Inspector> INSPECTORS = new ConcurrentHashMap<>();

    @Inject
    Studio studio;

    @OnOpen
    void open(WebSocketConnection page) {
        INSPECTORS.put(page.id(), new Inspector());
    }

    @OnClose
    void close(WebSocketConnection page) {
        INSPECTORS.remove(page.id());
    }

    /** The only word it knows: forget. */
    @OnTextMessage
    void forget(String word, WebSocketConnection page) {
        INSPECTORS.replace(page.id(), new Inspector());
    }

    @OnBinaryMessage
    void look(Buffer picture, WebSocketConnection page) {
        var inspector = INSPECTORS.get(page.id());
        if (inspector != null) {
            studio.ask(picture.getBytes(), inspector, answer -> page.sendBinary(Buffer.buffer(answer)).subscribe().with(done -> { }, failed -> { }));
        }
    }
}
