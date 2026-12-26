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
    filename: String,
    results: [mongoose.Schema.Types.Mixed],
    agree: Boolean,
    singleModel: { type: Boolean, default: false },
    feedback: { type: feedbackSchema, default: null },
  },
  { timestamps: true }
);

export default mongoose.model("Prediction", schema);
