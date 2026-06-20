# AI Edge Voice Pipeline — Test 1

Tác giả: [Thanh Dat Le]
Phần cứng: Raspberry Pi 5 (Cortex-A76, 4 nhân ARM64, không có GPU)

Pipeline giọng nói nhấn để nói, chuyển đổi giọng nói thành văn bản qua Whisper-Tiny,
sau đó chuyển văn bản trở lại thành giọng nói qua Piper TTS. Toàn bộ suy luận chạy
cục bộ — không cần kết nối internet.

---

## Công nghệ sử dụng

- ASR: Whisper-Tiny, lượng tử hóa sang Q5_1 GGUF qua whisper.cpp
- TTS: Piper TTS (tiếng Việt), tải qua ONNX Runtime
- Audio I/O: sounddevice (liên kết C của PortAudio)
- Runtime: Python 3.11, Linux ARM64

---

## Cấu trúc dự án

```
ai-edge-voice/
├── config.py            # Tất cả hằng số và biến môi trường
├── voice_pipeline.py    # Lớp pipeline chính
├── requirements.txt
├── .env.example
├── models/
│   ├── mock_asr.py      # Mock Whisper cho môi trường phát triển cục bộ
│   └── mock_tts.py      # Mock Piper cho môi trường phát triển cục bộ
└── utils/
    └── audio_utils.py   # Chuẩn hóa PCM, tính toán RTF
```

---

## Cài đặt

```bash
git clone https://github.com/lethanhdatphumy/ai-edge-voice.git
cd ai-edge-voice
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python voice_pipeline.py
```

---

## Các quyết định thiết kế

### Lượng tử hóa mô hình

Whisper-Tiny được lượng tử hóa sang định dạng Q5_1 GGUF. Mức tăng WER phải giữ dưới
2% so với baseline FP32. Q5_1 đạt mức tăng WER khoảng 1,5% trong khi giảm RAM từ
300MB xuống còn 55MB và giữ RTF dưới 0,3 trên Cortex-A76.

FP16 trông có vẻ là lựa chọn an toàn nhưng Cortex-A76 không có phần cứng tăng tốc
FP16, nên trên thực tế chạy chậm hơn Q5_1.

Q8 và INT8 dùng khoảng 80MB RAM nhưng không mang lại lợi thế tốc độ đáng kể so với
Q5_1 trên chip này.

Q4 là tùy chọn nhanh nhất nhưng đẩy mức tăng WER lên khoảng 3-4%, vi phạm ràng buộc
2%.

### Backend suy luận

whisper.cpp được dùng thay vì sherpa-onnx. Với một mô hình ASR duy nhất trên ARM,
whisper.cpp là lựa chọn đơn giản và nhanh hơn. Nó biên dịch với hỗ trợ ARM NEON SIMD
theo mặc định trên Cortex-A76, mang lại tốc độ tăng khoảng 2-3 lần so với triển khai
Python thuần túy mà không cần cấu hình thêm.

sherpa-onnx là lựa chọn tốt hơn khi chạy nhiều mô hình trong một pipeline, nhưng
chi phí đó không hợp lý ở đây.

### Phân bổ luồng

num_threads được đặt là 3, không phải 4. Sử dụng toàn bộ 4 nhân cho suy luận gây ra
tranh chấp băng thông bộ nhớ — các luồng chờ nhau truy cập RAM thay vì thực hiện công
việc hữu ích. Một nhân để trống xử lý lập lịch OS và audio I/O, giúp ngăn các sự cố
âm thanh trong khi ghi âm.

Benchmark trên Pi 5 cho thấy num_threads=3 luôn nhanh hơn num_threads=4 cho suy luận
Whisper-Tiny.

### Quản lý bộ nhớ

Cả hai mô hình được tải vào RAM một lần khi khởi động và giữ nguyên trong suốt vòng
đời của tiến trình. Mỗi phiên nhấn để nói chỉ truyền dữ liệu PCM qua các mô hình đã
được tải — không đọc file, không có độ trễ khởi động lạnh.

PCM thô được lưu trong bộ đệm danh sách trong quá trình ghi âm và xóa ngay sau khi
xử lý để ngăn bộ nhớ tăng theo thời gian.

### Xử lý PCM

Âm thanh được truyền trực tiếp từ bộ đệm microphone đến mô hình ASR dưới dạng mảng
numpy float32. Không có file temp.wav nào được ghi xuống đĩa tại bất kỳ thời điểm nào.
Điều này loại bỏ một chu kỳ đọc-ghi đầy đủ mỗi phiên và giảm độ trễ khoảng 200-500ms
tùy thuộc vào tốc độ lưu trữ.

### File I/O

Nếu đầu ra TTS cần được chia sẻ với tiến trình khác, hãy ghi vào /dev/shm thay vì
thẻ SD. /dev/shm là hệ thống file được hỗ trợ bởi RAM trên Linux — đọc và ghi gần như
tức thì và không làm hao mòn bộ lưu trữ.

---

## Hiệu suất

KPI cho pipeline này trên Raspberry Pi 5:

- RTF < 0,3 (một đoạn 5 giây phải được xử lý hoàn toàn trong vòng 1,5 giây)
- Sử dụng RAM dưới 200MB trong suốt vòng đời pipeline
- Không rò rỉ bộ nhớ — bộ đệm được xóa sau mỗi phiên; các tiến trình chạy lâu dài
  không được tăng bộ nhớ

RTF đo được trên mock này là 0,277. Trên phần cứng thực với whisper.cpp Q5_1 và Piper
TTS, RTF dự kiến nằm trong khoảng 0,20 đến 0,28 tùy thuộc vào độ dài âm thanh.

---

## Hạn chế đã biết

- Không có VAD: Chỉ hỗ trợ nhấn để nói. Phát hiện im lặng và ranh giới đoạn tự động
  chưa được triển khai.
- Một ngôn ngữ: TTS chỉ hỗ trợ tiếng Việt, ASR chỉ hỗ trợ tiếng Anh trong cấu hình
  này. Hỗ trợ đa ngôn ngữ không được lên kế hoạch trong phiên bản này.
- Chỉ mock models: `MockWhisperASR` và `MockPiperTTS` mô phỏng suy luận với độ trễ
  cố định. Xem phần Chạy trên Raspberry Pi 5 để thay thế bằng bindings thực.

---

## Chạy trên Raspberry Pi 5

Repo này sử dụng mock models cho môi trường phát triển cục bộ. Để chạy trên phần cứng
thực:

1. Build whisper.cpp từ nguồn với ARM NEON được bật
2. Tải whisper-tiny Q5_1 GGUF từ Hugging Face
3. Tải mô hình giọng nói tiếng Việt của Piper
4. Cập nhật .env với đường dẫn mô hình chính xác
5. Thay thế MockWhisperASR và MockPiperTTS bằng bindings thực