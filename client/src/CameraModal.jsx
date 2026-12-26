import { useEffect, useRef, useState, useCallback } from "react";
import { Camera, X, RefreshCw, ImagePlus, AlertTriangle, CheckCircle2, RotateCcw } from "lucide-react";

/**
 * Real in-browser camera viewfinder powered by navigator.mediaDevices.getUserMedia.
 * Requests explicit camera permission, renders a live video feed with capture reticle,
 * supports front/rear switching, and cleanly stops all tracks on capture or close.
 */
export default function CameraModal({ onCapture, onClose, onFallbackFile }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const [facingMode, setFacingMode] = useState("environment");
  const [status, setStatus] = useState("requesting"); // requesting | live | preview | error
  const [errorMsg, setErrorMsg] = useState("");
  const [shotUrl, setShotUrl] = useState(null);
  const [shotBlob, setShotBlob] = useState(null);

  const [attempt, setAttempt] = useState(0);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    stopStream();

    (async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        if (!cancelled) {
          setStatus("error");
          setErrorMsg("Your browser does not support live camera access here. Use HTTPS or upload an image file instead.");
        }
        return;
      }

      try {
        let stream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { ideal: facingMode },
              width: { ideal: 1280 },
              height: { ideal: 720 },
            },
            audio: false,
          });
        } catch {
          stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        }

        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }
        setStatus("live");
      } catch (err) {
        if (cancelled) return;
        setStatus("error");
        if (err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError") {
          setErrorMsg(
            "Camera permission was denied. Click the camera/lock icon in your browser address bar, allow Camera access, and try again."
          );
        } else if (err?.name === "NotFoundError" || err?.name === "DevicesNotFoundError") {
          setErrorMsg("No camera device was detected on this computer or phone.");
        } else if (err?.name === "NotReadableError" || err?.name === "TrackStartError") {
          setErrorMsg("Your camera is already being used by another application. Close it and retry.");
        } else {
          setErrorMsg(err?.message || "Unable to start camera. Please upload a photo instead.");
        }
      }
    })();

    return () => {
      cancelled = true;
      stopStream();
    };
  }, [facingMode, attempt, stopStream]);

  useEffect(() => {
    return () => {
      if (shotUrl) URL.revokeObjectURL(shotUrl);
    };
  }, [shotUrl]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") {
        stopStream();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, stopStream]);

  const handleCapture = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth) return;

    const maxDim = 960;
    const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.max(1, Math.round(video.videoWidth * scale));
    const h = Math.max(1, Math.round(video.videoHeight * scale));

    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    if (facingMode === "user") {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, w, h);

    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        stopStream();
        if (shotUrl) URL.revokeObjectURL(shotUrl);
        setShotBlob(blob);
        setShotUrl(URL.createObjectURL(blob));
        setStatus("preview");
      },
      "image/jpeg",
      0.92
    );
  };

  const handleUsePhoto = () => {
    if (!shotBlob) return;
    const captured = new File([shotBlob], `camera-${Date.now()}.jpg`, { type: "image/jpeg" });
    stopStream();
    onCapture(captured);
  };

  const retryCamera = () => {
    setStatus("requesting");
    setErrorMsg("");
    setAttempt((n) => n + 1);
  };

  const handleRetake = () => {
    if (shotUrl) URL.revokeObjectURL(shotUrl);
    setShotUrl(null);
    setShotBlob(null);
    retryCamera();
  };

  const handleFlip = () => {
    setStatus("requesting");
    setErrorMsg("");
    setFacingMode((prev) => (prev === "environment" ? "user" : "environment"));
  };

  const handleClose = () => {
    stopStream();
    onClose();
  };

  return (
    <div className="cam-backdrop" role="dialog" aria-modal="true" aria-label="Live camera capture" onClick={handleClose}>
      <div className="cam-modal" onClick={(e) => e.stopPropagation()}>
        <div className="cam-head">
          <div>
            <b>Live Camera Scanner</b>
            <span>{status === "live" ? "Position waste item inside the frame" : status === "preview" ? "Review captured photo" : "Waiting for camera permission"}</span>
          </div>
          <button type="button" className="cam-close" onClick={handleClose} aria-label="Close camera">
            <X size={18} />
          </button>
        </div>

        <div className="cam-stage">
          {status === "requesting" && (
            <div className="cam-state">
              <div className="cam-spinner" />
              <b>Requesting camera permission…</b>
              <p>Tap <strong>Allow</strong> in your browser prompt to open the live camera.</p>
            </div>
          )}

          {status === "error" && (
            <div className="cam-state error">
              <div className="cam-err-icon"><AlertTriangle size={28} /></div>
              <b>Camera unavailable</b>
              <p>{errorMsg}</p>
              <div className="cam-err-actions">
                <button type="button" className="eco-btn mint sm" onClick={retryCamera}>
                  <RefreshCw size={15} /> Try Again
                </button>
                <button
                  type="button"
                  className="eco-btn dark-outline sm"
                  onClick={() => {
                    handleClose();
                    onFallbackFile?.();
                  }}
                >
                  <ImagePlus size={15} /> Upload File Instead
                </button>
              </div>
            </div>
          )}

          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className={`cam-video ${status === "live" ? "show" : ""} ${facingMode === "user" ? "mirror" : ""}`}
          />

          {status === "live" && (
            <div className="cam-reticle">
              <span className="tl" /><span className="tr" /><span className="bl" /><span className="br" />
            </div>
          )}

          {status === "preview" && shotUrl && (
            <img src={shotUrl} alt="Captured waste preview" className="cam-shot" />
          )}
        </div>

        <div className="cam-controls">
          {status === "live" && (
            <>
              <button type="button" className="cam-icon-btn" onClick={handleFlip} title="Switch camera" aria-label="Switch camera">
                <RefreshCw size={18} />
              </button>
              <button type="button" className="cam-shutter" onClick={handleCapture} aria-label="Take photo">
                <span className="cam-shutter-inner"><Camera size={22} /></span>
              </button>
              <button
                type="button"
                className="cam-icon-btn"
                onClick={() => {
                  handleClose();
                  onFallbackFile?.();
                }}
                title="Upload from gallery"
                aria-label="Upload from gallery"
              >
                <ImagePlus size={18} />
              </button>
            </>
          )}

          {status === "preview" && (
            <div className="cam-preview-actions">
              <button type="button" className="eco-btn dark-outline" onClick={handleRetake}>
                <RotateCcw size={16} /> Retake
              </button>
              <button type="button" className="eco-btn mint" onClick={handleUsePhoto}>
                <CheckCircle2 size={17} /> Use Photo &amp; Scan
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
