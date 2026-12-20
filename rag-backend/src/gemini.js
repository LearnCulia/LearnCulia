const { GoogleGenerativeAI } = require("@google/generative-ai");

const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

const embeddingModel = genAI.getGenerativeModel({ model: "models/gemini-embedding-2" });
const chatModel = genAI.getGenerativeModel({ model: "models/gemini-3.8-flash" });

const getEmbedding = async (text) => {
  const result = await embeddingModel.embedContent({
    content: { role: "user", parts: [{ text }] },
    outputDimensionality: 384,
  });
  return result.embedding.values;
};

const chat = async (prompt) => {
  const result = await chatModel.generateContent(prompt);
  return result.response.text();
};

module.exports = { getEmbedding, chat };
