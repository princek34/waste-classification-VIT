import mongoose from "mongoose";

const feedbackSchema = new mongoose.Schema(
  {
    isCorrect: Boolean,
    actualLabel: String,
    comment: String,
    submittedAt: Date,
  },
  { _id: false }
);

const schema = new mongoose.Schema(
  {
    filename: { type: String, trim: true, maxlength: 200 },
    results: [mongoose.Schema.Types.Mixed],
    ensemble: { type: mongoose.Schema.Types.Mixed, default: null },
    // Explicit null for single-model scans so agreement KPI is never falsely inflated
    agree: { type: Boolean, default: null },
    singleModel: { type: Boolean, default: false },
    feedback: { type: feedbackSchema, default: null },
  },
  { timestamps: true }
);

schema.index({ createdAt: -1 });
schema.index({ singleModel: 1, agree: 1 });
schema.index({ "ensemble.label": 1 });
schema.index({ "feedback.isCorrect": 1 });

export default mongoose.model("Prediction", schema);
