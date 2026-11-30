"""Flask application factory, REST API endpoints, and SSE real-time stream."""

from __future__ import annotations

import atexit
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import platform
import queue
import signal
import socket
import sys
import time
from typing import Any, Iterator

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

import config
from camera.mlx90640 import CameraInterface
from database.db import DatabaseManager
from database.predictions import PredictionRepository
from inference.model_loader import ModelLoader
from services.camera_service import CameraService
from services.event_bus import EventBus
from services.prediction_service import PredictionService
from services.statistics_service import StatisticsService

logger = logging.getLogger("waste_classifier.app")


class AppContext:
    """Container holding application services for clean lifecycle management."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        repository: PredictionRepository,
        model_loader: ModelLoader,
        event_bus: EventBus,
        camera_service: CameraService,
        statistics_service: StatisticsService,
        prediction_service: PredictionService,
    ) -> None:
        self.db_manager = db_manager
        self.repository = repository
        self.model_loader = model_loader
        self.event_bus = event_bus
        self.camera_service = camera_service
        self.statistics_service = statistics_service
        self.prediction_service = prediction_service
        self.started_at = time.monotonic()

    def start(self) -> None:
        """Start background camera and prediction services."""
        self.camera_service.start()
        self.prediction_service.start()

    def stop(self) -> None:
        """Stop background services and release hardware resources cleanly."""
        self.prediction_service.stop()
        self.camera_service.stop()


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    """Serialize an event dictionary into Server-Sent Events wire format."""
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


def _get_system_info(app_ctx: AppContext) -> dict[str, Any]:
    """Gather lightweight host/Raspberry Pi runtime status without external calls."""
    uptime_sec = max(0, int(time.monotonic() - app_ctx.started_at))
    return {
        "hostname": socket.gethostname(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "uptime_seconds": uptime_sec,
        "server_time": datetime.now(timezone.utc).isoformat(),
    }


def create_app(
    *,
    db_path: Path | str | None = None,
    model_path: Path | str | None = None,
    camera: CameraInterface | None = None,
    start_services: bool = True,
    inference_interval_seconds: float | None = None,
    camera_refresh_rate_hz: float | None = None,
) -> Flask:
    """Create and configure the Flask web application."""
    config.configure_logging()

    app = Flask(
        __name__,
        template_folder=str(config.BASE_DIR / "templates"),
        static_folder=str(config.BASE_DIR / "static"),
    )
    app.config["JSON_SORT_KEYS"] = False

    db_manager = DatabaseManager(db_path=db_path or config.DB_PATH)
    db_manager.initialize()
    repository = PredictionRepository(db_manager)

    model_loader = ModelLoader(model_path=model_path or config.MODEL_PATH)
    model_loader.load()

    event_bus = EventBus()
    statistics_service = StatisticsService(repository=repository, event_bus=event_bus)

    camera_service = CameraService(
        camera=camera,
        event_bus=event_bus,
        refresh_rate_hz=(
            camera_refresh_rate_hz
            if camera_refresh_rate_hz is not None
            else config.CAMERA_REFRESH_RATE_HZ
        ),
    )
    prediction_service = PredictionService(
        camera_service=camera_service,
        model_loader=model_loader,
        statistics_service=statistics_service,
        event_bus=event_bus,
        inference_interval_seconds=(
            inference_interval_seconds
            if inference_interval_seconds is not None
            else config.INFERENCE_INTERVAL_SECONDS
        ),
    )

    app_ctx = AppContext(
        db_manager=db_manager,
        repository=repository,
        model_loader=model_loader,
        event_bus=event_bus,
        camera_service=camera_service,
        statistics_service=statistics_service,
        prediction_service=prediction_service,
    )
    app.extensions["waste_ctx"] = app_ctx

    if start_services:
        app_ctx.start()

    @app.route("/")
    def index() -> str:
        """Render the live thermal monitoring and waste classification dashboard."""
        return render_template(
            "index.html",
            app_name=config.APP_NAME,
            app_subtitle=config.APP_SUBTITLE,
            model_filename=config.MODEL_FILENAME,
        )

    @app.route("/api/status", methods=["GET"])
    def api_status() -> Response:
        """Return camera status, model status, system info, app status, and ROI configuration."""
        return jsonify(
            {
                "application": {
                    "name": config.APP_NAME,
                    "subtitle": config.APP_SUBTITLE,
                    "status": "running",
                    "inference_interval_seconds": prediction_service._inference_interval,
                },
                "system": _get_system_info(app_ctx),
                "camera": camera_service.get_status(),
                "model": model_loader.get_status().to_dict(),
                "roi": config.get_roi_config(),
            }
        )

    @app.route("/api/thermal", methods=["GET"])
    def api_thermal() -> Response:
        """Return the latest cached thermal matrix, temperature statistics, and ROI configuration."""
        frame = camera_service.get_latest_frame()
        cam_status = camera_service.get_status()
        roi_info = config.get_roi_config()
        if frame is None:
            return jsonify(
                {
                    "available": False,
                    "frame": None,
                    "camera": cam_status,
                    "roi": roi_info,
                }
            )
        return jsonify(
            {
                "available": True,
                "frame": frame.to_payload(),
                "camera": cam_status,
                "roi": roi_info,
            }
        )

    @app.route("/api/prediction", methods=["GET"])
    def api_prediction() -> Response:
        """Return the latest genuine model prediction if available."""
        return jsonify(prediction_service.get_latest_prediction_payload())

    @app.route("/api/history", methods=["GET"])
    def api_history() -> Response:
        """Return paginated prediction history from SQLite."""
        try:
            limit = int(request.args.get("limit", config.HISTORY_DEFAULT_LIMIT))
            offset = int(request.args.get("offset", 0))
        except ValueError:
            return jsonify({"error": "Invalid limit or offset query parameter."}), 400

        return jsonify(statistics_service.get_history(limit=limit, offset=offset))

    @app.route("/api/statistics", methods=["GET"])
    def api_statistics() -> Response:
        """Return total wet/dry classifications and percentages."""
        return jsonify(statistics_service.get_statistics())

    @app.route("/api/charts", methods=["GET"])
    def api_charts() -> Response:
        """Return Chart.js-ready historical distribution and trend data."""
        try:
            limit = int(request.args.get("limit", config.CHART_HISTORY_LIMIT))
        except ValueError:
            return jsonify({"error": "Invalid limit query parameter."}), 400

        return jsonify(statistics_service.get_charts(limit=limit))

    @app.route("/api/history/clear", methods=["POST"])
    def api_history_clear() -> Response:
        """Clear prediction history after explicit confirmation."""
        payload = request.get_json(silent=True) or {}
        if payload.get("confirmed") is not True:
            return (
                jsonify(
                    {
                        "error": "Confirmation required. Send JSON body {\"confirmed\": true}."
                    }
                ),
                400,
            )

        result = statistics_service.clear_history()
        return jsonify({"cleared": True, **result})

    @app.route("/api/stream", methods=["GET"])
    def api_stream() -> Response:
        """Stream real-time thermal frames, predictions, and status updates via SSE."""
        subscriber_queue = event_bus.subscribe()

        @stream_with_context
        def event_generator() -> Iterator[str]:
            try:
                latest_frame = camera_service.get_latest_frame()
                snapshot = {
                    "camera": camera_service.get_status(),
                    "model": model_loader.get_status().to_dict(),
                    "thermal": latest_frame.to_payload() if latest_frame is not None else None,
                    "prediction": prediction_service.get_latest_prediction_payload(),
                    "statistics": statistics_service.get_statistics(),
                    "roi": config.get_roi_config(),
                }
                yield _format_sse("snapshot", snapshot)

                while True:
                    try:
                        event = subscriber_queue.get(timeout=config.SSE_HEARTBEAT_SECONDS)
                        yield _format_sse(event.event, event.data)
                    except queue.Empty:
                        yield _format_sse(
                            "heartbeat",
                            {
                                "server_time": datetime.now(timezone.utc).isoformat(),
                                "camera": camera_service.get_status(),
                            },
                        )
            finally:
                event_bus.unsubscribe(subscriber_queue)

        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
        return Response(event_generator(), mimetype="text/event-stream", headers=headers)

    return app


def main() -> None:
    """Run the production-ready local Flask server on Raspberry Pi."""
    app = create_app(start_services=True)
    app_ctx: AppContext = app.extensions["waste_ctx"]

    def _shutdown_handler(*_args: Any) -> None:
        logger.info("Shutdown signal received; stopping services...")
        app_ctx.stop()
        sys.exit(0)

    atexit.register(app_ctx.stop)
    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    logger.info("Starting %s on http://%s:%d", config.APP_NAME, config.HOST, config.PORT)
    app.run(
        host=config.HOST,
        port=config.PORT,
        debug=False,
        threaded=True,
        use_reloader=False,
    )


if __name__ == "__main__":
    main()
