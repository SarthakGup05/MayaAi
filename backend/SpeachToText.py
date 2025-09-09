import time
import os
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

class ConsoleSpeechToText:
    def __init__(self):
        """Initialize with a minimal browser window"""
        self.driver = None
        self.setup_driver()
    
    def setup_driver(self):
        """Setup Chrome WebDriver with minimal UI"""
        chrome_options = Options()
        
        # Minimize browser window but keep it visible
        chrome_options.add_argument("--window-size=400,300")
        chrome_options.add_argument("--window-position=0,0")
        
        # Allow microphone access
        chrome_options.add_argument("--use-fake-ui-for-media-stream")
        chrome_options.add_argument("--allow-running-insecure-content")
        chrome_options.add_argument("--disable-web-security")
        
        # Grant microphone permission automatically
        chrome_options.add_experimental_option("prefs", {
            "profile.default_content_setting_values.media_stream_mic": 1,
            "profile.default_content_settings.popups": 0
        })
        
        service = Service(ChromeDriverManager().install())
        self.driver = webdriver.Chrome(service=service, options=chrome_options)
        
        # Minimize the window
        self.driver.minimize_window()
    
    def create_minimal_speech_page(self):
        """Create a minimal HTML page for speech recognition"""
        return """
        <!DOCTYPE html>
        <html>
        <head><title>Speech Recognition</title></head>
        <body>
            <div id="status">Ready</div>
            <script>
                let recognition;
                let finalTranscript = '';
                
                if ('webkitSpeechRecognition' in window) {
                    recognition = new webkitSpeechRecognition();
                } else if ('SpeechRecognition' in window) {
                    recognition = new SpeechRecognition();
                }
                
                if (recognition) {
                    recognition.continuous = true;
                    recognition.interimResults = true;
                    recognition.lang = 'en-US';
                    
                    recognition.onresult = function(event) {
                        let interimTranscript = '';
                        for (let i = event.resultIndex; i < event.results.length; i++) {
                            const transcript = event.results[i][0].transcript;
                            if (event.results[i].isFinal) {
                                finalTranscript += transcript + ' ';
                            } else {
                                interimTranscript += transcript;
                            }
                        }
                        window.speechResult = finalTranscript;
                        window.interimResult = interimTranscript;
                    };
                    
                    recognition.onerror = function(event) {
                        window.speechError = event.error;
                    };
                }
                
                function startRecognition() {
                    if (recognition) {
                        finalTranscript = '';
                        recognition.start();
                        return true;
                    }
                    return false;
                }
                
                function stopRecognition() {
                    if (recognition) {
                        recognition.stop();
                    }
                }
                
                window.speechResult = '';
                window.interimResult = '';
                window.speechError = '';
            </script>
        </body>
        </html>
        """
    
    def listen_and_print(self, duration=30, language='en-US'):
        """Listen for speech and print results to console"""
        try:
            # Create and load minimal HTML
            html_content = self.create_minimal_speech_page()
            with open('minimal_speech.html', 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            self.driver.get(f"file://{os.path.abspath('minimal_speech.html')}")
            time.sleep(2)  # Wait for page load
            
            # Set language and start recognition
            self.driver.execute_script(f"recognition.lang = '{language}';")
            started = self.driver.execute_script("return startRecognition();")
            
            if not started:
                print("❌ Speech recognition not supported")
                return ""
            
            print("🎤 Listening... (speak now)")
            print(f"⏱️  Recording for {duration} seconds")
            print("-" * 50)
            
            # Monitor and print real-time results
            last_result = ""
            start_time = time.time()
            
            while time.time() - start_time < duration:
                current_result = self.driver.execute_script("return window.speechResult || '';")
                interim_result = self.driver.execute_script("return window.interimResult || '';")
                error = self.driver.execute_script("return window.speechError || '';")
                
                if error:
                    print(f"❌ Error: {error}")
                    break
                
                # Print new speech as it comes in
                if current_result != last_result:
                    if current_result.strip():
                        # Clear the line and print new result
                        print(f"\r✅ Final: {current_result.strip()}", end="", flush=True)
                        if current_result != last_result:
                            print()  # New line for new final result
                    last_result = current_result
                
                # Show interim results
                if interim_result.strip():
                    print(f"\r💭 Interim: {current_result.strip()} {interim_result.strip()}", end="", flush=True)
                
                time.sleep(0.1)
            
            # Stop recording
            self.driver.execute_script("stopRecognition();")
            time.sleep(1)
            
            # Get final result
            final_text = self.driver.execute_script("return window.speechResult || '';")
            print("\n" + "="*50)
            print(f"🎯 Final Result: {final_text.strip()}")
            
            return final_text.strip()
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return ""
    
    def continuous_listening(self):
        """Continuous listening mode with console output"""
        try:
            html_content = self.create_minimal_speech_page()
            with open('minimal_speech.html', 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            self.driver.get(f"file://{os.path.abspath('minimal_speech.html')}")
            time.sleep(2)
            
            started = self.driver.execute_script("return startRecognition();")
            if not started:
                print("❌ Speech recognition not supported")
                return
            
            print("🎤 Continuous listening mode activated")
            print("💡 Press Ctrl+C to stop")
            print("-" * 50)
            
            last_result = ""
            while True:
                current_result = self.driver.execute_script("return window.speechResult || '';")
                interim_result = self.driver.execute_script("return window.interimResult || '';")
                
                if current_result != last_result and current_result.strip():
                    print(f"🗣️  {current_result.strip()}")
                    last_result = current_result
                
                if interim_result.strip():
                    print(f"\r💭 {interim_result.strip()}", end="", flush=True)
                
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n🛑 Stopping continuous listening...")
            self.driver.execute_script("stopRecognition();")
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    def close(self):
        """Clean up resources"""
        if self.driver:
            self.driver.quit()
        if os.path.exists('minimal_speech.html'):
            os.remove('minimal_speech.html')

# Simple usage functions
def quick_listen(duration=10, language='en-US'):
    """Quick speech-to-text function"""
    stt = ConsoleSpeechToText()
    try:
        result = stt.listen_and_print(duration, language)
        return result
    finally:
        stt.close()

def continuous_mode():
    """Start continuous listening mode"""
    stt = ConsoleSpeechToText()
    try:
        stt.continuous_listening()
    finally:
        stt.close()

# Main execution
if __name__ == "__main__":
    print("🎙️  Console Speech-to-Text")
    print("=" * 30)
    
    while True:
        print("\nChoose an option:")
        print("1. Quick listen (10 seconds)")
        print("2. Custom duration")
        print("3. Continuous mode")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            print("\n" + "="*30)
            result = quick_listen(10)
            if result:
                print(f"\n📝 Transcript saved to console!")
        
        elif choice == '2':
            try:
                duration = int(input("Enter duration in seconds: "))
                print("\n" + "="*30)
                result = quick_listen(duration)
                if result:
                    print(f"\n📝 Transcript saved to console!")
            except ValueError:
                print("❌ Invalid duration")
        
        elif choice == '3':
            print("\n" + "="*30)
            continuous_mode()
        
        elif choice == '4':
            print("👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid choice")
