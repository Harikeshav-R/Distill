// Toast Notification Styles
const toastStyle = document.createElement('style');
toastStyle.textContent = `
  .distill-toast {
    position: fixed;
    top: 20px;
    right: 20px;
    z-index: 10000;
    background: #1f2937; /* Dark gray/black */
    color: #f3f4f6; /* White/gray */
    padding: 12px 16px;
    border-radius: 8px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1), 0 2px 4px rgba(0,0,0,0.06);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 14px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    opacity: 0;
    transform: translateY(-10px);
    transition: opacity 0.3s ease, transform 0.3s ease;
    pointer-events: none; /* Don't block clicks */
  }
  .distill-toast.show {
    opacity: 1;
    transform: translateY(0);
  }
  .distill-toast-title {
    font-weight: 600;
    color: #60a5fa; /* Blue-400 */
  }
  .distill-toast-stats {
    font-size: 12px;
    color: #9ca3af; /* Gray-400 */
  }
`;
document.head.appendChild(toastStyle);

// Helper to show toast
function showToast(title, stats) {
  let toast = document.querySelector('.distill-toast');
  if (!toast) {
    toast = document.createElement('div');
    toast.className = 'distill-toast';
    document.body.appendChild(toast);
  }

  toast.innerHTML = `
        <div class="distill-toast-title">${title}</div>
        <div class="distill-toast-stats">${stats}</div>
    `;

  // Trigger reflow
  void toast.offsetWidth;

  toast.classList.add('show');

  // Hide after 5 seconds
  setTimeout(() => {
    toast.classList.remove('show');
  }, 5000);
}




// Settings
let backendUrl = 'http://localhost:8000';
let compressionRate = 0.5;
let autoCompress = false;

// Load settings
chrome.storage.sync.get(['backendUrl', 'compressionRate', 'autoCompress'], (items) => {
  if (items.backendUrl) backendUrl = items.backendUrl;
  if (items.compressionRate) compressionRate = parseFloat(items.compressionRate);
  if (items.autoCompress !== undefined) autoCompress = items.autoCompress;
});

// Helper to find the input area
function findInputArea() {
  // 1. Try generic and specific selectors
  // ChatGPT uses #prompt-textarea
  // Gemini uses contenteditable="true" and role="textbox"
  const strategies = [
    () => document.getElementById('prompt-textarea'),
    () => document.querySelector('div[contenteditable="true"]'),
    () => document.querySelector('textarea:not([style*="display: none"])'),
    () => document.querySelector('[role="textbox"]'),
    // Fallback: Check active element if the user is typing
    () => {
      const active = document.activeElement;
      if (active && (active.isContentEditable || active.tagName === 'TEXTAREA' || active.tagName === 'INPUT')) {
        return active;
      }
      return null;
    }
  ];

  for (const strategy of strategies) {
    const el = strategy();
    if (el && el.isConnected && el.checkVisibility && el.checkVisibility()) return el;
    if (el && el.isConnected) return el; // Fallback if checkVisibility not supported
  }

  return null;
}

// Helper to get text from input
function getInputText(element) {
  if (!element) return null;

  if (element.tagName === 'TEXTAREA' || element.tagName === 'INPUT') {
    return element.value;
  } else {
    // For contenteditable div, sometimes innerText is weird
    // Check for <p> tags inside
    const paragraphs = element.querySelectorAll('p');
    if (paragraphs.length > 0) {
      return Array.from(paragraphs).map(p => p.textContent).join('\n');
    }
    return element.innerText || element.textContent;
  }
}

// Helper to set text to input
function setInputText(element, text) {
  if (element.tagName === 'TEXTAREA' || element.tagName === 'INPUT') {
    element.value = text;
  } else {
    // If it has <p> tags, try to preserve structure? 
    // Usually replacing innerText puts it in one block. LLMs handle newlines fine.
    // But for ChatGPT, if we replace innerText directly, sometimes React gets confused.
    // Let's try to clear and create a <p>
    element.innerHTML = `<p>${text}</p>`;
  }

  // Dispatch events to trigger UI updates (React/Vue/etc)
  element.dispatchEvent(new Event('input', { bubbles: true }));
  element.dispatchEvent(new Event('change', { bubbles: true }));

  // For some specific complex editors like ProseMirror (used by some LLMs), we might need more simulated events
  // Trying a keyup event
  // const event = new KeyboardEvent('keyup', {
  //   key: ' ',
  //   code: 'Space',
  //   charCode: 32,
  //   keyCode: 32,
  //   bubbles: true
  // });
  // element.dispatchEvent(event);
}

// Helper to find Send Button
function findSendButton(inputArea) {
  // Strategy: Look for button siblings or parent's siblings
  // ChatGPT: data-testid="send-button"
  // Gemini: aria-label="Send message" or similar

  // 1. Look globally/semi-globally if input is known
  let btn = document.querySelector('button[data-testid="send-button"]');
  if (btn) return btn;

  btn = document.querySelector('button[aria-label*="Send"]');
  if (btn) return btn;

  // 2. Look relative to input area (up 2-3 levels then querySelector)
  let parent = inputArea.parentElement;
  for (let i = 0; i < 4; i++) {
    if (!parent) break;
    // Look for button with Send label or SVG icon
    const send = parent.querySelector('button[aria-label*="Send"], button svg');

    if (send) {
      // If we found an SVG, get closest button
      if (send.tagName === 'svg' || send.tagName === 'SVG') {
        return send.closest('button');
      }
      return send;
    }
    parent = parent.parentElement;
  }
  return null;
}

// Track attached elements in this session
const attachedInputs = new WeakSet();
const attachedButtons = new WeakSet();

// Attach auto-compress listeners (Enter key & Send Button)
function attachDistillListeners(inputArea) {
  // Check if we already attached listeners to this specific input in THIS session
  if (attachedInputs.has(inputArea)) return;

  // Auto-compress Logic
  if (autoCompress) {
    // Mark as attached
    attachedInputs.add(inputArea);

    let isProcessing = false;

    const handleAutoCompress = async (e, triggerType) => {
      if (isProcessing) return; // Allow re-triggered events through

      const text = getInputText(inputArea);
      if (text && text.trim().length > 10) {
        console.log(`Auto-compress triggered via ${triggerType}`);

        // Stop the site from seeing the event
        e.preventDefault();
        e.stopPropagation();
        e.stopImmediatePropagation();

        // Optional: Show some visual feedback? 
        const originalCursor = document.body.style.cursor;
        document.body.style.cursor = 'wait';

        isProcessing = true; // Set flag to allow re-trigger

        try {
          const runtime = (typeof browser !== 'undefined') ? browser.runtime : chrome.runtime;
          const response = await new Promise((resolve, reject) => {
            runtime.sendMessage({
              action: 'compress_prompt',
              backendUrl: backendUrl,
              context: text,
              rate: compressionRate
            }, (resp) => {
              if (chrome.runtime.lastError) reject(chrome.runtime.lastError);
              else resolve(resp);
            });
          });

          if (response && response.success) {
            const compressedText = response.data.compressed_prompt;
            setInputText(inputArea, compressedText);

            console.log('Auto-compression done. Dispatching original event...');

            // Show Notification
            // Backend returns: origin_tokens, compressed_tokens, ratio, rate
            if (response.data.origin_tokens && response.data.compressed_tokens) {
              const percent = response.data.rate ? response.data.rate : '0%';
              showToast(
                'Prompt Compressed',
                `Tokens: ${response.data.origin_tokens} → ${response.data.compressed_tokens} (${percent} size)`
              );
            } else {
              // Fallback if stats missing
              showToast('Prompt Compressed', 'Text has been optimized.');
            }

            // Wait a tick for UI update
            setTimeout(() => {
              if (triggerType === 'Enter') {
                // Dispatch a new Enter key event
                const enterEvent = new KeyboardEvent('keydown', {
                  key: 'Enter',
                  code: 'Enter',
                  keyCode: 13,
                  charCode: 13,
                  bubbles: true,
                  cancelable: true,
                  view: window
                });
                inputArea.dispatchEvent(enterEvent);
              } else if (triggerType === 'Click') {
                // Re-find button to be safe or use what triggered it if possible
                const sendBtn = findSendButton(inputArea);
                if (sendBtn) sendBtn.click();
              }

              // Reset flag after dispatch
              setTimeout(() => {
                isProcessing = false;
                document.body.style.cursor = originalCursor;
              }, 500);
            }, 100);

          } else {
            console.error('Auto-compress failed:', response.error);
            isProcessing = false;
            document.body.style.cursor = originalCursor;
          }
        } catch (err) {
          console.error('Auto-compress error:', err);
          isProcessing = false;
          document.body.style.cursor = originalCursor;
        }
      }
    };

    // 1. Enter Key Listener (Capture Phase)
    inputArea.addEventListener('keydown', async (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        await handleAutoCompress(e, 'Enter');
      }
    }, true);

    // 2. Send Button Listener (Capture Phase)
    const sendBtn = findSendButton(inputArea);
    if (sendBtn) {
      console.log('Found Send Button:', sendBtn);
      if (!attachedButtons.has(sendBtn)) {
        attachedButtons.add(sendBtn);
        sendBtn.addEventListener('click', async (e) => {
          await handleAutoCompress(e, 'Click');
        }, true);
      }
    } else {
      console.log('Could not find Send Button (yet). check MutationObserver.');
    }
  }
}

// Watch for changes
const observer = new MutationObserver((mutations) => {
  const inputArea = findInputArea();
  if (inputArea) {
    attachDistillListeners(inputArea);
  }
});

observer.observe(document.body, {
  childList: true,
  subtree: true
});

// Initial check
setTimeout(() => {
  const inputArea = findInputArea();
  if (inputArea) {
    attachDistillListeners(inputArea);
  }
}, 1000);
