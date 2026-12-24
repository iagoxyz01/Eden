// SpriteForge SDK for C++17: ask a running SpriteForge for characters from a game or an editor.
//
// One header, no dependencies. License: Apache-2.0. Start the server with: spriteforge serve
// Link with ws2_32 on Windows (MSVC does it by itself).
//
//   #include "spriteforge.hpp"
//
//   spriteforge::Client forge;                       // http://127.0.0.1:8000
//   auto done = forge.make("lutadora de fogo com espada", "lutadora", "meu-jogo", "adam",
//       [](const spriteforge::Json& job) {           // called at each change
//         std::printf("%3.0f%%\n", job["progress"].number() * 100);
//         return true;                               // false cancels the job
//       });
//
// Every call blocks, so an editor runs it on a thread of its own; use one Client per thread.
// Errors are thrown as spriteforge::Error, and a cancelled job as spriteforge::Cancelled.
// The server is local and speaks plain HTTP; https addresses are refused.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif
#else
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace spriteforge {

// status is the HTTP code, or 0 when there was no answer.
class Error : public std::runtime_error {
 public:
  explicit Error(const std::string& text, int code = 0) : std::runtime_error(text), status(code) {}
  int status;
};

class Cancelled : public Error {
 public:
  using Error::Error;
};

// --- JSON ---------------------------------------------------------------------------------
class Json {
 public:
  enum class Kind { null, boolean, number, string, array, object };
  using Array = std::vector<Json>;
  using Object = std::map<std::string, Json>;

  Json() = default;
  Json(std::nullptr_t) {}
  Json(bool v) : kind_(Kind::boolean), number_(v) {}
  Json(int v) : kind_(Kind::number), number_(v) {}
  Json(double v) : kind_(Kind::number), number_(v) {}
  Json(const char* v) : kind_(Kind::string), string_(v) {}
  Json(std::string v) : kind_(Kind::string), string_(std::move(v)) {}
  Json(Array v) : kind_(Kind::array), array_(std::move(v)) {}
  Json(Object v) : kind_(Kind::object), object_(std::move(v)) {}

  Kind kind() const { return kind_; }
  bool is_null() const { return kind_ == Kind::null; }
  bool boolean() const { return need(Kind::boolean), number_ != 0; }
  double number() const { return need(Kind::number), number_; }
  const std::string& string() const { return need(Kind::string), string_; }
  const Array& array() const { return need(Kind::array), array_; }
  const Object& object() const { return need(Kind::object), object_; }
  // A missing key reads as null, so optional fields need no test of their own.
  const Json& operator[](const std::string& key) const {
    static const Json none;
    auto found = object().find(key);
    return found == object_.end() ? none : found->second;
  }

  std::string dump() const {
    switch (kind_) {
      case Kind::null: return "null";
      case Kind::boolean: return number_ != 0 ? "true" : "false";
      case Kind::number: {
        char text[32];
        std::snprintf(text, sizeof text, "%.17g", number_);
        for (char* c = text; *c; ++c)
          if (*c == ',') *c = '.';  // some locales write 0,5
        return text;
      }
      case Kind::string: return quoted(string_);
      case Kind::array: {
        std::string out = "[";
        for (const auto& v : array_) out += (out.size() > 1 ? "," : "") + v.dump();
        return out + "]";
      }
      case Kind::object: {
        std::string out = "{";
        for (const auto& [k, v] : object_) out += (out.size() > 1 ? "," : "") + quoted(k) + ":" + v.dump();
        return out + "}";
      }
    }
    return "null";
  }

  static Json parse(const std::string& text) {
    Parser p{text};
    Json out = p.value(0);
    p.space();
    if (p.at != text.size()) p.fail();
    return out;
  }

 private:
  struct Parser {
    const std::string& s;
    std::size_t at = 0;

    [[noreturn]] void fail() const { throw Error("invalid JSON at byte " + std::to_string(at)); }
    char peek() const { return at < s.size() ? s[at] : '\0'; }
    void space() {
      while (at < s.size() && (s[at] == ' ' || s[at] == '\n' || s[at] == '\r' || s[at] == '\t')) ++at;
    }
    bool take(char c) { return peek() == c ? (++at, true) : false; }
    void word(const char* w) {
      for (; *w; ++w)
        if (!take(*w)) fail();
    }
    unsigned hex() {
      unsigned out = 0;
      for (int i = 0; i < 4; ++i, ++at) {
        const char c = peek();
        if (c >= '0' && c <= '9') out = out * 16 + unsigned(c - '0');
        else if (c >= 'a' && c <= 'f') out = out * 16 + unsigned(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') out = out * 16 + unsigned(c - 'A' + 10);
        else fail();
      }
      return out;
    }
    std::string text() {
      std::string out;
      if (!take('"')) fail();
      while (!take('"')) {
        if (at >= s.size()) fail();
        const char c = s[at++];
        if (c != '\\') {
          out += c;
          continue;
        }
        const char e = peek();
        ++at;
        switch (e) {
          case '"': case '\\': case '/': out += e; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          case 'u': {
            unsigned u = hex();
            if (u >= 0xD800 && u < 0xDC00 && take('\\')) {
              if (!take('u')) fail();
              u = 0x10000 + ((u - 0xD800) << 10) + ((hex() - 0xDC00) & 0x3FF);
            }
            if (u < 0x80) out += char(u);
            else if (u < 0x800) (out += char(0xC0 | u >> 6)) += char(0x80 | (u & 63));
            else if (u < 0x10000)
              ((out += char(0xE0 | u >> 12)) += char(0x80 | (u >> 6 & 63))) += char(0x80 | (u & 63));
            else
              (((out += char(0xF0 | u >> 18)) += char(0x80 | (u >> 12 & 63))) +=
               char(0x80 | (u >> 6 & 63))) += char(0x80 | (u & 63));
            break;
          }
          default: fail();
        }
      }
      return out;
    }
    double number() {  // by hand, because strtod follows the locale of the game
      const bool minus = take('-');
      double out = 0;
      int shift = 0;
      if (peek() < '0' || peek() > '9') fail();
      while (peek() >= '0' && peek() <= '9') out = out * 10 + (s[at++] - '0');
      if (take('.'))
        for (; peek() >= '0' && peek() <= '9'; --shift) out = out * 10 + (s[at++] - '0');
      if (take('e') || take('E')) {
        const bool down = take('-');
        if (!down) take('+');
        int power = 0;
        while (peek() >= '0' && peek() <= '9') power = std::min(power * 10 + (s[at++] - '0'), 400);
        shift += down ? -power : power;
      }
      double scale = 1;
      for (int i = 0; i < std::abs(shift); ++i) scale *= 10;
      out = shift < 0 ? out / scale : out * scale;
      return minus ? -out : out;
    }
    Json value(int depth) {
      if (depth > 100) fail();
      space();
      switch (peek()) {
        case 'n': word("null"); return {};
        case 't': word("true"); return true;
        case 'f': word("false"); return false;
        case '"': return text();
        case '[': {
          Array out;
          ++at;
          space();
          if (take(']')) return out;
          do {
            out.push_back(value(depth + 1));
            space();
          } while (take(','));
          if (!take(']')) fail();
          return out;
        }
        case '{': {
          Object out;
          ++at;
          space();
          if (take('}')) return out;
          do {
            space();
            std::string key = text();
            space();
            if (!take(':')) fail();
            out[std::move(key)] = value(depth + 1);
            space();
          } while (take(','));
          if (!take('}')) fail();
          return out;
        }
        default: return number();
      }
    }
  };

  static std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (const char c : text) {
      if (c == '"' || c == '\\') (out += '\\') += c;
      else if (static_cast<unsigned char>(c) < 0x20) {
        char code[8];
        std::snprintf(code, sizeof code, "\\u%04x", unsigned(c));
        out += code;
      } else out += c;
    }
    return out + '"';
  }

  void need(Kind kind) const {
    if (kind != kind_) throw Error("the JSON has another type than expected");
  }

  Kind kind_ = Kind::null;
  double number_ = 0;
  std::string string_;
  Array array_;
  Object object_;
};

namespace detail {

inline std::string sha256(const std::string& data) {
  static const std::uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  const auto turn = [](std::uint32_t x, int n) { return x >> n | x << (32 - n); };
  const auto block = [&](const unsigned char* p) {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = std::uint32_t(p[i * 4]) << 24 | std::uint32_t(p[i * 4 + 1]) << 16 |
             std::uint32_t(p[i * 4 + 2]) << 8 | p[i * 4 + 3];
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] + (turn(w[i - 15], 7) ^ turn(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] +
             (turn(w[i - 2], 17) ^ turn(w[i - 2], 19) ^ w[i - 2] >> 10);
    std::uint32_t v[8];
    std::copy(h, h + 8, v);
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t a = v[7] + (turn(v[4], 6) ^ turn(v[4], 11) ^ turn(v[4], 25)) +
                              ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
      const std::uint32_t b = (turn(v[0], 2) ^ turn(v[0], 13) ^ turn(v[0], 22)) +
                              ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
      std::copy_backward(v, v + 7, v + 8);
      v[4] += a;
      v[0] = a + b;
    }
    for (int i = 0; i < 8; ++i) h[i] += v[i];
  };
  const auto* bytes = reinterpret_cast<const unsigned char*>(data.data());
  const std::size_t whole = data.size() / 64 * 64;
  for (std::size_t i = 0; i < whole; i += 64) block(bytes + i);
  std::string tail = data.substr(whole) + '\x80';
  tail.resize(tail.size() <= 56 ? 56 : 120, '\0');
  for (int i = 7; i >= 0; --i) tail += char(std::uint64_t(data.size()) * 8 >> (i * 8));
  for (std::size_t i = 0; i < tail.size(); i += 64)
    block(reinterpret_cast<const unsigned char*>(tail.data()) + i);
  std::string out;
  char part[9];
  for (const auto x : h) {
    std::snprintf(part, sizeof part, "%08x", unsigned(x));
    out += part;
  }
  return out;
}

inline std::string quote(const std::string& text, const char* keep = "-_.~") {
  std::string out;
  char code[4];
  for (const char c : text) {
    const auto u = static_cast<unsigned char>(c);
    const bool plain = (u >= '0' && u <= '9') || (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') ||
                       (u != 0 && std::string(keep).find(c) != std::string::npos);
    if (plain) out += c;
    else {
      std::snprintf(code, sizeof code, "%%%02X", u);
      out += code;
    }
  }
  return out;
}

inline std::string read(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}

inline void write(const std::filesystem::path& path, const std::string& data) {
  std::filesystem::create_directories(path.parent_path());
  auto partial = path;
  partial += ".part";
  std::ofstream out(partial, std::ios::binary);
  out.write(data.data(), std::streamsize(data.size()));
  out.close();
  if (!out) throw Error("could not write " + path.string());
  std::filesystem::rename(partial, path);
}

inline std::string digest(const std::filesystem::path& path) {
  return std::filesystem::is_regular_file(path) ? sha256(read(path)) : "";
}

// A path of the package inside the game folder. Anything that could leave it is refused.
inline std::filesystem::path inside(const std::filesystem::path& root, const std::string& path) {
#ifdef __cpp_char8_t
  const std::filesystem::path part(std::u8string(path.begin(), path.end()));
#else
  const auto part = std::filesystem::u8path(path);
#endif
  bool bad = path.empty() || part.is_absolute() || part.has_root_name() || part.has_root_directory() ||
             path.find('\\') != std::string::npos || path.find(':') != std::string::npos;
  for (const auto& piece : part) bad = bad || piece == ".." || piece == ".";
  if (bad) throw Error("unsafe path in the package: " + path);
  return root / part;
}

class Socket {
 public:
#ifdef _WIN32
  using Handle = SOCKET;
  static constexpr Handle none = INVALID_SOCKET;
#else
  using Handle = int;
  static constexpr Handle none = -1;
#endif
  Socket(const std::string& host, const std::string& port, int timeout_s) {
#ifdef _WIN32
    static const int started = [] {
      WSADATA data;
      return WSAStartup(MAKEWORD(2, 2), &data);
    }();
    if (started != 0) throw Error("the Windows network could not start");
#endif
    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* found = nullptr;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &found) != 0) return;
    for (auto* a = found; a && handle_ == none; a = a->ai_next) {
      handle_ = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
      if (handle_ == none) continue;
#ifdef _WIN32
      const DWORD wait = DWORD(timeout_s) * 1000;
      const auto* value = reinterpret_cast<const char*>(&wait);
#else
      timeval wait{};
      wait.tv_sec = timeout_s;
      const auto* value = &wait;
#endif
      setsockopt(handle_, SOL_SOCKET, SO_RCVTIMEO, value, sizeof wait);
      setsockopt(handle_, SOL_SOCKET, SO_SNDTIMEO, value, sizeof wait);
#ifdef SO_NOSIGPIPE
      const int on = 1;
      setsockopt(handle_, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
      if (::connect(handle_, a->ai_addr, static_cast<int>(a->ai_addrlen)) != 0) close();
    }
    freeaddrinfo(found);
  }
  ~Socket() { close(); }
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;

  bool open() const { return handle_ != none; }
  bool send(const std::string& data) {
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;  // a closed connection is an error here, not a signal
#else
    const int flags = 0;
#endif
    for (std::size_t at = 0; at < data.size();) {
      const auto n = ::send(handle_, data.data() + at, static_cast<int>(std::min<std::size_t>(
                                                           data.size() - at, 1 << 20)), flags);
      if (n <= 0) return false;
      at += std::size_t(n);
    }
    return true;
  }
  // Everything until the server closes the connection. False when it broke or took too long.
  bool receive(std::string& out) {
    std::vector<char> part(1 << 16);
    for (;;) {
      const auto n = ::recv(handle_, part.data(), static_cast<int>(part.size()), 0);
      if (n == 0) return true;
      if (n < 0) return false;
      out.append(part.data(), std::size_t(n));
    }
  }

 private:
  void close() {
    if (handle_ == none) return;
#ifdef _WIN32
    closesocket(handle_);
#else
    ::close(handle_);
#endif
    handle_ = none;
  }
  Handle handle_ = none;
};

}  // namespace detail

// What an import did to the game folder.
struct Synced {
  int version = 0;
  std::vector<std::string> written, removed, edited;
};

// --- client -------------------------------------------------------------------------------
class Client {
 public:
  // Gets the job at each change; return false to cancel it.
  using Progress = std::function<bool(const Json&)>;

  explicit Client(const std::string& url = "http://127.0.0.1:8000", int timeout_s = 60)
      : timeout_s_(timeout_s) {
    const std::string scheme = "http://";
    if (url.compare(0, scheme.size(), scheme) != 0) throw Error("the address starts with http://");
    host_ = url.substr(scheme.size());
    host_ = host_.substr(0, host_.find('/'));
    const auto colon = host_.rfind(':');
    const bool numbered = colon != std::string::npos && host_.find(']', colon) == std::string::npos;
    port_ = numbered ? host_.substr(colon + 1) : "80";
    name_ = numbered ? host_.substr(0, colon) : host_;
    if (name_.size() > 2 && name_.front() == '[') name_ = name_.substr(1, name_.size() - 2);
  }

  // A new sheet from free text. Nothing is drawn before approve().
  Json create(const std::string& text, const std::string& character_id = "", const std::string& name = "") {
    return post("/characters", Json::Object{
        {"text", text}, {"name", name}, {"id", character_id.empty() ? Json() : Json(character_id)}});
  }
  Json character(const std::string& id) { return get(of(id)); }
  Json edit(const std::string& id, Json::Object attributes) {
    return call("PATCH", of(id), Json(Json::Object{{"attributes", std::move(attributes)}}));
  }
  Json approve(const std::string& id) { return post(of(id) + "/approve-spec"); }

  // These return a job. Options are those of the route, such as mode, animations and gear.
  // Asking for the same drawing twice does not draw again; {"reuse", false} insists.
  Json animate(const std::string& id, Json::Object options = {}) {
    options.emplace("mode", "CONSISTENT");
    return post(of(id) + "/animations", std::move(options));
  }
  Json compile(const std::string& id) { return post(of(id) + "/compile"); }
  // Redo some drawings and compile the next version. frames are positions in animation.json;
  // without them, the server redoes the drawings that its checker marked as defective.
  Json repair(const std::string& id, const std::string& animation = "", const std::vector<int>& frames = {}) {
    return post(of(id) + "/repair", Json::Object{
        {"animation", animation.empty() ? Json() : Json(animation)},
        {"frames", Json::Array(frames.begin(), frames.end())}});
  }

  Json job(const std::string& id) { return get("/jobs/" + detail::quote(id)); }
  Json cancel(const std::string& id) { return post("/jobs/" + detail::quote(id) + "/cancel"); }
  Json wait(Json job, const Progress& progress = nullptr,
            std::chrono::milliseconds every = std::chrono::milliseconds(500)) {
    const std::string id = job["id"].string();
    std::string seen;
    bool asked = false;
    for (;;) {
      const std::string now = job["status"].dump() + job["progress"].dump() + job["message"].dump();
      const bool more = !progress || now == seen || progress(job);
      seen = now;
      if (!job["finished_at"].is_null()) break;
      if (!more && !asked) {
        asked = true;
        job = cancel(id);
        continue;
      }
      std::this_thread::sleep_for(every);
      job = this->job(id);
    }
    const auto& status = job["status"].string();
    if (status == "cancelled") throw Cancelled("job " + id + " was cancelled");
    if (status != "succeeded") throw Error(job["error"].is_null() ? "job " + status : job["error"].string());
    return job;
  }

  Json manifest(const std::string& id) { return get(of(id) + "/manifest"); }
  // "current" and "versions", newest first.
  Json versions(const std::string& id) { return get(of(id) + "/versions"); }
  Json use_version(const std::string& id, int version) {
    return post(of(id) + "/versions/" + std::to_string(version) + "/use");
  }
  // One call to know if there is something to import: it changes when any file does.
  std::string delivery_hash(const std::string& id, const std::string& adapter = "generic") {
    return get(files_of(id, adapter))["delivery_hash"].string();
  }

  // Bring a game folder up to date, downloading only what is different. A file that someone edited
  // by hand after the last import is left alone and listed in edited, unless overwrite_edits.
  // The note in .spriteforge/ is the same one that the Python SDK writes. version 0: the one in use.
  Synced sync(const std::string& id, const std::filesystem::path& folder,
              const std::string& adapter = "generic", int version = 0, bool overwrite_edits = false) {
    const std::string base = files_of(id, adapter);
    const Json wanted = get(base + (version ? "?version=" + std::to_string(version) : ""));
    Synced out;
    out.version = int(wanted["version"].number());
    const auto note = detail::inside(folder, ".spriteforge/" + id + "." + adapter + ".json");
    Json::Object before, after;
    if (std::filesystem::is_regular_file(note)) before = Json::parse(detail::read(note))["files"].object();

    std::vector<std::pair<std::string, std::string>> fresh;
    for (const auto& file : wanted["files"].array()) {
      const auto& path = file["path"].string();
      const auto& hash = file["sha256"].string();
      const std::string here = detail::digest(detail::inside(folder, path));
      after[path] = hash;
      if (here == hash) continue;
      const auto old = before.find(path);
      if (!here.empty() && old != before.end() && here != old->second.string() && !overwrite_edits) {
        after[path] = old->second;
        out.edited.push_back(path);
        continue;
      }
      std::string data = send("GET", base + "/" + detail::quote(path, "-_.~/") +
                                         "?version=" + std::to_string(out.version));
      if (detail::sha256(data) != hash)
        throw Error(path + " changed on the server during the import; try again");
      fresh.emplace_back(path, std::move(data));
    }
    // Pictures first: an engine that reloads by itself finds them when the text files change.
    std::stable_partition(fresh.begin(), fresh.end(), [](const auto& f) {
      return f.first.size() > 4 && f.first.compare(f.first.size() - 4, 4, ".png") == 0;
    });
    for (const auto& [path, data] : fresh) {
      detail::write(detail::inside(folder, path), data);
      out.written.push_back(path);
    }
    for (const auto& [path, hash] : before) {
      if (after.count(path)) continue;
      const auto target = detail::inside(folder, path);
      const std::string here = detail::digest(target);
      if (here.empty()) continue;
      if (here != hash.string() && !overwrite_edits) {
        out.edited.push_back(path);
        continue;
      }
      std::filesystem::remove(target);
      out.removed.push_back(path);
    }
    detail::write(note, Json(Json::Object{{"character_id", id}, {"adapter", adapter},
                                          {"version", out.version}, {"files", after}}).dump());
    return out;
  }

  // From a description to the files in the game folder. The sheet is approved without a person
  // looking at it; use the single steps to review it.
  Synced make(const std::string& text, const std::string& id, const std::filesystem::path& folder,
              const std::string& adapter = "generic", const Progress& progress = nullptr,
              Json::Object options = {}) {
    create(text, id);
    approve(id);
    wait(animate(id, std::move(options)), progress);
    wait(compile(id), progress);
    return sync(id, folder, adapter);
  }

  // Any other route of /v1. Every one is listed at /docs of the server.
  Json get(const std::string& path) { return Json::parse(send("GET", path)); }
  Json post(const std::string& path, Json::Object body = {}) { return call("POST", path, Json(std::move(body))); }
  Json call(const std::string& method, const std::string& path, const Json& body) {
    return Json::parse(send(method, path, body.dump()));
  }

 private:
  static std::string of(const std::string& id) { return "/characters/" + detail::quote(id); }
  static std::string files_of(const std::string& id, const std::string& adapter) {
    return of(id) + "/export/" + detail::quote(adapter) + "/files";
  }

  std::string send(const std::string& method, const std::string& path, const std::string& body = "") {
    detail::Socket socket(name_, port_, timeout_s_);
    if (!socket.open())
      throw Error("no SpriteForge at http://" + host_ + "; start it with: spriteforge serve");
    std::string raw;
    const bool sent = socket.send(
        method + " /v1" + path + " HTTP/1.1\r\nHost: " + host_ + "\r\nConnection: close\r\n" +
        (body.empty() ? "" : "Content-Type: application/json\r\n") +
        "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
    const bool whole = socket.receive(raw) && sent;
    const auto split = raw.find("\r\n\r\n");
    if (split == std::string::npos || raw.size() < 12)
      throw Error("the server at http://" + host_ + " did not answer");
    std::string head = raw.substr(0, split);
    std::transform(head.begin(), head.end(), head.begin(), [](char c) {
      return c >= 'A' && c <= 'Z' ? char(c + 32) : c;
    });
    const int status = std::atoi(raw.c_str() + 9);
    std::string content = raw.substr(split + 4);
    if (head.find("\r\ntransfer-encoding: chunked") != std::string::npos) {
      content = joined(content);
    } else {
      const auto at = head.find("\r\ncontent-length: ");
      const auto size = at == std::string::npos ? content.size()
                                                : std::strtoull(head.c_str() + at + 18, nullptr, 10);
      if (content.size() < size || (at == std::string::npos && !whole))
        throw Error("the answer to " + path + " was cut off");
      content.resize(std::size_t(size));
    }
    if (status >= 400) throw Error(reason(content, status), status);
    return content;
  }

  static std::string joined(const std::string& raw) {
    std::string out;
    for (std::size_t at = 0;;) {
      const auto line = raw.find("\r\n", at);
      if (line == std::string::npos) throw Error("the answer was cut off");
      const std::size_t size = std::strtoull(raw.c_str() + at, nullptr, 16);
      if (size == 0) return out;
      if (size > raw.size() - line - 2) throw Error("the answer was cut off");
      out.append(raw, line + 2, size);
      at = line + 2 + size + 2;
      if (at > raw.size()) throw Error("the answer was cut off");
    }
  }

  static std::string reason(const std::string& content, int status) {
    try {
      const Json detail = Json::parse(content)["detail"];
      return detail.kind() == Json::Kind::string ? detail.string() : detail.dump();
    } catch (const Error&) {
      return "HTTP " + std::to_string(status);
    }
  }

  std::string host_, name_, port_;
  int timeout_s_;
};

}  // namespace spriteforge
