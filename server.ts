import { GoogleGenAI } from "@google/genai";
import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";

// Tiện ích hỗ trợ retry khi gọi Gemini API để xử lý lỗi quá tải (503)
async function fetchWithRetry(apiCall: () => Promise<any>, maxRetries = 3, delay = 2000) {
  for (let i = 0; i < maxRetries; i++) {
    try {
      return await apiCall();
    } catch (error: any) {
      const msg = error?.message || "";
      const status = error?.status;
      const isOverloaded = status === 503 || msg.includes("503") || msg.includes("high demand") || msg.includes("overloaded");
      
      if (isOverloaded && i < maxRetries - 1) {
        console.log(`Gemini API overloaded. Retrying in ${delay * (i + 1)}ms... (Attempt ${i + 1} of ${maxRetries})`);
        await new Promise(res => setTimeout(res, delay * (i + 1))); // Tăng thời gian chờ theo mỗi lần retry
        continue;
      }
      throw error;
    }
  }
}

// Helper function to convert raw PCM to WAV
function pcmToWav(pcmData: Buffer, sampleRate: number, numChannels: number): Buffer {
  const byteRate = sampleRate * numChannels * 2;
  const blockAlign = numChannels * 2;
  const dataSize = pcmData.length;
  const buffer = Buffer.alloc(44 + dataSize);

  // RIFF chunk descriptor
  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(36 + dataSize, 4);
  buffer.write('WAVE', 8);

  // fmt sub-chunk
  buffer.write('fmt ', 12);
  buffer.writeUInt32LE(16, 16); // Subchunk1Size (16 for PCM)
  buffer.writeUInt16LE(1, 20);  // AudioFormat (1 for PCM)
  buffer.writeUInt16LE(numChannels, 22); // NumChannels
  buffer.writeUInt32LE(sampleRate, 24); // SampleRate
  buffer.writeUInt32LE(byteRate, 28); // ByteRate
  buffer.writeUInt16LE(blockAlign, 32); // BlockAlign
  buffer.writeUInt16LE(16, 34); // BitsPerSample

  // data sub-chunk
  buffer.write('data', 36);
  buffer.writeUInt32LE(dataSize, 40);

  // Copy raw PCM data. (Gemini PCM is little-endian)
  pcmData.copy(buffer, 44);

  return buffer;
}

// Chuyển đổi lỗi thành thông báo thân thiện
function getFriendlyErrorMessage(error: any): string {
  let errorMessage = error?.message || "Có lỗi xảy ra, vui lòng thử lại sau.";
  
  if (error?.status === 503 || errorMessage.includes("503") || errorMessage.includes("high demand") || errorMessage.includes("overloaded")) {
    return "Hệ thống AI hiện đang xử lý lượng yêu cầu quá lớn. Vui lòng thử lại sau ít phút.";
  }

  try {
    const parsed = JSON.parse(errorMessage);
    if (parsed?.error?.message) {
      if (parsed.error.message.includes("high demand") || parsed.error.code === 503) {
        return "Hệ thống AI hiện đang xử lý lượng yêu cầu quá lớn. Mạng đang bận, vui lòng thử lại sau.";
      }
      return parsed.error.message;
    }
  } catch (e) {
    // Không phải định dạng JSON, bỏ qua
  }
  
  return errorMessage;
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  // Add JSON body parser
  app.use(express.json());

  // API Route for Paraphrase Analysis
  app.post("/api/analyze", async (req, res) => {
    try {
      const { content, questions, questionImage } = req.body;
      if (!content || (!questions && !questionImage)) {
         res.status(400).json({ error: "Missing content or questions/image" });
         return;
      }

      if (!process.env.GEMINI_API_KEY) {
         res.status(500).json({ error: "Missing GEMINI_API_KEY configuration" });
         return;
      }

      const ai = new GoogleGenAI({
        apiKey: process.env.GEMINI_API_KEY,
        httpOptions: {
          headers: {
            "User-Agent": "aistudio-build",
          },
        },
      });

      const promptText = `Đóng vai trò là một chuyên gia ngôn ngữ và giảng viên IELTS xuất sắc. Nhiệm vụ của bạn là giúp học sinh phân tích chi tiết kỹ thuật Paraphrase (diễn đạt lại) giữa Câu hỏi và Bài Đọc/Nghe.
Dưới đây là 2 dữ liệu tôi cung cấp:
[KHUNG 1 - NỘI DUNG]: 
${content}
[KHUNG 2 - CÂU HỎI]: 
${questions || "(Học sinh đã đính kèm ảnh chụp danh sách câu hỏi thay vì văn bản)"}

YÊU CẦU THỰC HIỆN TỪNG BƯỚC:
Đọc kỹ văn bản ở [KHUNG 1] và danh sách câu hỏi ở [KHUNG 2] (nếu có ảnh, hãy đọc từng câu hỏi trong ảnh).
Rà soát TẤT CẢ các câu hỏi. BẮT BUỘC KHÔNG ĐƯỢC BỎ SÓT BẤT KỲ CÂU HỎI NÀO.
Đối chiếu từng câu hỏi với văn bản để xác định chính xác vị trí chứa thông tin trả lời.
Trình bày kết quả duy nhất dưới dạng 1 BẢNG gồm 4 cột.
CẤU TRÚC BẢNG:
Cột 1: Câu hỏi & Từ khóa (Ghi rõ số thứ tự câu hỏi và CHỈ trích xuất 1 từ/cụm từ khóa duy nhất cho mỗi hàng. Không gộp nhiều từ khóa vào 1 ô).
Cột 2: Paraphrase trong bài (CHỈ trích xuất chính xác 1 từ/cụm từ khóa đồng nghĩa tương ứng với Cột 1 xuất hiện trong bài đọc/nghe).
Cột 3: Nghĩa Tiếng Việt (Dịch nghĩa tiếng Việt của cặp từ đó).
Cột 4: Ví dụ đơn giản (Tự viết 1 câu ví dụ tiếng Anh đơn giản có sử dụng từ/cụm từ ở Cột 2. Lưu ý: PHẢI IN ĐẬM từ/cụm từ đó trong câu ví dụ bằng cú pháp **từ khóa**).

LƯU Ý NGHIÊM NGẶT:
- Tách riêng từng cặp từ khóa/paraphrase ra thành TỪNG HÀNG (DÒNG) RIÊNG BIỆT trong bảng. NẾU 1 câu hỏi có 3 cụm từ được paraphrase thì PHẢI tách thành 3 hàng ngang khác nhau, mỗi dòng ghi rõ số thứ tự câu hỏi (Ví dụ dòng 1: Câu 1 - keyword A | paraphrase A; dòng 2: Câu 1 - keyword B | paraphrase B). TUYỆT ĐỐI KHÔNG dính chùm nhiều từ khóa vào cùng 1 ô.
- Các keyword ở Cột 1 và Cột 2 phải tương xứng, đối chiếu 1-1 với nhau trên cùng 1 hàng ngang.
- Chỉ trích xuất ngắn gọn, đúng trọng tâm từ khóa, không viết câu dài dòng ở Cột 1 và Cột 2.
- Cột 4 (Ví dụ), BẮT BUỘC phải in đậm (**từ khóa**) từ/cụm từ được lấy từ Cột 2.
- Moi ra bằng hết những từ vựng/ý tưởng được diễn đạt lại.
- Chỉ hiển thị bảng Markdown kết quả, không cần giải thích dài dòng.`;

      let multimodalContents: any[] = [];
      if (questionImage) {
        const matches = questionImage.match(/^data:(image\/[a-zA-Z]+);base64,(.*)$/);
        if (matches) {
          multimodalContents.push({
            inlineData: {
              data: matches[2],
              mimeType: matches[1]
            }
          });
        }
      }
      multimodalContents.push(promptText);

      const response = await fetchWithRetry(() => ai.models.generateContent({
        model: "gemini-2.5-flash",
        contents: multimodalContents,
        config: {
          systemInstruction: "Bạn phải xử lý cực kỳ nhanh dưới 10 giây. Chỉ trả lời bằng bảng Markdown.",
        }
      }));

      res.json({ result: response.text });
    } catch (error: any) {
      console.error("Gemini API Error:", error);
      res.status(500).json({ error: getFriendlyErrorMessage(error) });
    }
  });

  // API Route for Vocabulary Extraction
  app.post("/api/vocab", async (req, res) => {
    try {
      const { content } = req.body;
      if (!content) {
         res.status(400).json({ error: "Missing content" });
         return;
      }

      if (!process.env.GEMINI_API_KEY) {
         res.status(500).json({ error: "Missing GEMINI_API_KEY configuration" });
         return;
      }

      const ai = new GoogleGenAI({
        apiKey: process.env.GEMINI_API_KEY,
        httpOptions: {
          headers: {
            "User-Agent": "aistudio-build",
          },
        },
      });

      const prompt = `Đóng vai trò là một chuyên gia ngôn ngữ và giảng viên IELTS xuất sắc.
Dưới đây là một bài đọc/transcript IELTS:
[NỘI DUNG]: 
${content}

YÊU CẦU:
Hãy trích xuất chính xác 50 từ vựng hoặc cụm từ quan trọng nhất từ văn bản trên.
TIÊU CHÍ CHỌN LỌC TỪ VỰNG:
- Ưu tiên các cụm từ thông dụng (collocations, phrasal verbs, idioms).
- Chọn lọc các từ vựng khó, mang tính học thuật cao (Band 8.0 - 8.5).
- Các từ vựng bám sát chủ đề chính của bài đọc/nghe.
- Những từ có tần suất xuất hiện cao trong các kỳ thi IELTS.

Trình bày kết quả dưới dạng 1 BẢNG duy nhất gồm 6 cột:
Cột 1: Từ vựng / Cụm từ. BẮT BUỘC ĐỊNH DẠNG KÈM LINK PHÁT ÂM THEO MẪU: [🔊](#play-từ_khóa) liền kề từ chính. Ví dụ: [🔊](#play-essential) essential (adj) hoặc [🔊](#play-take_for_granted) take for granted (v.phr). LƯU Ý: KHÔNG DÙNG markdown code (backtick) để bao quanh link này, và thay khoảng trắng bằng dấu gạch dưới _ trong đường dẫn link #play-.
Cột 2: Từ đồng nghĩa (Synonyms) - Liệt kê 1-2 từ đồng nghĩa hữu ích.
Cột 3: Nghĩa Tiếng Việt theo đúng ngữ cảnh trong bài.
Cột 4: Ví dụ trong bài (Trích xuất ngắn gọn nguyên văn đoạn chứa từ đó trong văn bản, BẮT BUỘC IN ĐẬM từ khóa).
Cột 5: Ví dụ đơn giản (Tự viết 1 câu ví dụ tiếng Anh chuẩn xác để học sinh dễ áp dụng cho Speaking/Writing, BẮT BUỘC IN ĐẬM từ khóa).
Cột 6: Dịch nghĩa (Dịch sang Tiếng Việt toàn bộ câu "Ví dụ đơn giản" ở Cột 5).

LƯU Ý NGHIÊM NGẶT:
- Bảng phải gồm khoảng 50 dòng tương ứng 50 từ/cụm từ.
- Ở Cột 4 và Cột 5, BẮT BUỘC phải in đậm từ khóa bằng cú pháp **từ khóa**.
- Chỉ trả về duy nhất một bảng Markdown, không có văn bản giải thích.`;

      const response = await fetchWithRetry(() => ai.models.generateContent({
        model: "gemini-2.5-flash",
        contents: prompt,
        config: {
          systemInstruction: "Bạn phải xử lý cực kỳ nhanh dưới 10 giây. Chỉ trả lời bằng bảng Markdown.",
        }
      }));

      res.json({ result: response.text });
    } catch (error: any) {
      console.error("Gemini API Error:", error);
      res.status(500).json({ error: getFriendlyErrorMessage(error) });
    }
  });

  // API Route for Application (Practical Examples)
  app.post("/api/application", async (req, res) => {
    try {
      const { content } = req.body;
      if (!content) {
         res.status(400).json({ error: "Missing content" });
         return;
      }

      if (!process.env.GEMINI_API_KEY) {
         res.status(500).json({ error: "Missing GEMINI_API_KEY configuration" });
         return;
      }

      const ai = new GoogleGenAI({
        apiKey: process.env.GEMINI_API_KEY,
        httpOptions: {
          headers: {
            "User-Agent": "aistudio-build",
          },
        },
      });

      const prompt = `Bạn là chuyên gia IELTS xuất sắc. Dựa vào nội dung bài học/đọc/nghe dưới đây:
"${content}"

Hãy CHỌN LỌC và TRÍCH XUẤT 1-2 ví dụ thực tế (real-life examples) hoặc ý tưởng xuất sắc nhất từ chính bài này mà học sinh có thể dùng làm ví dụ dẫn chứng (hoặc ý tưởng) để trả lời trong IELTS Speaking hoặc Writing.

Với mỗi ví dụ, VUI LÒNG TRÌNH BÀY NHƯ SAU BẰNG MARKDOWN:
- **💡Dùng cho Topic (Speaking/Writing):** (ghi rõ topic, ví dụ: Environment, Technology, Education...)
- **🎯Ý tưởng / Ví dụ bằng Tiếng Anh:** (viết 1-2 câu tiếng anh ấn tượng, sử dụng các từ vựng/collocation hay có sẵn trong bài)
- **🇻🇳Giải thích / Dịch nghĩa:** (giải thích ngắn gọn ý đó là gì và bằng cách nào nó áp dụng cho topic)

YÊU CẦU:
- BẮT BUỘC in đậm các từ vựng học thuật/collocation trong câu Tiếng Anh.
- Trình bày dạng Markdown đẹp mắt, mạch lạc, dễ đọc. Không có text thừa.`;

      const response = await fetchWithRetry(() => ai.models.generateContent({
        model: "gemini-2.5-flash",
        contents: prompt,
        config: {
          systemInstruction: "Xử lý cực nhanh dưới 10 giây. Chỉ trả lời bằng Markdown, giữ định dạng đẹp.",
        }
      }));

      res.json({ result: response.text });
    } catch (error: any) {
      console.error("Gemini API Error (Application):", error);
      res.status(500).json({ error: getFriendlyErrorMessage(error) });
    }
  });

  // API Route for Text-to-Speech
  app.post("/api/tts", async (req, res) => {
    try {
      const { text } = req.body;
      if (!text) {
         res.status(400).json({ error: "Missing text" });
         return;
      }
      if (!process.env.GEMINI_API_KEY) {
         res.status(500).json({ error: "Missing GEMINI_API_KEY configuration" });
         return;
      }

      const url = `https://translate.googleapis.com/translate_tts?client=tw-ob&tl=en-US&q=${encodeURIComponent(text)}`;
      const externalResp = await fetch(url);
      if (!externalResp.ok) throw new Error("Voice API overloaded");
      
      const arrayBuffer = await externalResp.arrayBuffer();
      const base64Audio = Buffer.from(arrayBuffer).toString('base64');
      
      res.json({ audio: base64Audio, format: 'audio/mpeg' });
    } catch (error: any) {
      console.error("Gemini TTS Error:", error);
      res.status(500).json({ error: getFriendlyErrorMessage(error) });
    }
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    // Serve static files in production
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*all", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
