const { GoogleGenAI } = require("@google/genai");

const genAI = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const getEmbedding = async (text) => {
  const result = await genAI.models.embedContent({
    model: "gemini-embedding-2",
    contents: text,
    config: { outputDimensionality: 384 },
  });
  return result.embeddings[0].values;
};

const chat = async (prompt) => {
  const result = await genAI.models.generateContent({
    model: "gemini-3.8-flash",
    contents: prompt
  });
  return result.text;
};

module.exports = { getEmbedding, chat };
