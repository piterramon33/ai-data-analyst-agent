import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

/** Model answers are Markdown. Raw HTML is not rendered (react-markdown's default). */
export function Markdown({ text, className = "" }: { text: string; className?: string }) {
  return (
    <div className={`prose-answer ${className}`}>
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown>
    </div>
  );
}
