import React, { useEffect, useId, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight } from 'lucide-react'

// Use the plot's own space. The signed-in sidebar and the standalone page have
// different available widths even at the same browser size.
export function useStudyWidth(defaultWidth: number) {
  const [element, ref] = useState<SVGSVGElement | null>(null)
  const [width, resize] = useState(defaultWidth)
  useEffect(() => {
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      if (entry?.contentRect.width)
        resize(
          Math.min(
            defaultWidth,
            Math.max(230, Math.floor(entry.contentRect.width)),
          ),
        )
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [element, defaultWidth])
  return { ref, width }
}

export function StudyTable({
  name,
  children,
}: {
  name: string
  children: React.ReactElement
}) {
  const box = useRef<HTMLDivElement>(null)
  const id = useId()
  const [edges, setEdges] = useState({ left: false, right: false })
  useEffect(() => {
    const node = box.current!
    const measure = () => {
      const left = node.scrollLeft > 1
      const right = node.scrollWidth - node.clientWidth - node.scrollLeft > 1
      setEdges((last) =>
        last.left === left && last.right === right ? last : { left, right },
      )
    }
    const observer = new ResizeObserver(measure)
    observer.observe(node)
    if (node.firstElementChild) observer.observe(node.firstElementChild)
    node.addEventListener('scroll', measure, { passive: true })
    measure()
    return () => {
      observer.disconnect()
      node.removeEventListener('scroll', measure)
    }
  }, [])
  function move(direction: number) {
    const node = box.current!
    node.scrollBy({
      left: direction * Math.max(1, Math.round(node.clientWidth * 0.75)),
    })
  }
  const wide = edges.left || edges.right
  return (
    <>
      {wide && (
        <div className="sp-column-tools">
          <span>Scroll columns</span>
          <button
            type="button"
            aria-label={'Previous columns in ' + name}
            aria-controls={id}
            aria-disabled={!edges.left}
            onClick={() => edges.left && move(-1)}
          >
            <ChevronLeft size={18} aria-hidden />
          </button>
          <button
            type="button"
            aria-label={'Next columns in ' + name}
            aria-controls={id}
            aria-disabled={!edges.right}
            onClick={() => edges.right && move(1)}
          >
            <ChevronRight size={18} aria-hidden />
          </button>
        </div>
      )}
      <div
        className="sp-scroll"
        id={id}
        ref={box}
        role="region"
        aria-label={name}
        // Keyboard users need a tab stop for native horizontal scrolling.
        // The named region remains a region so the table keeps its semantics.
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
        tabIndex={wide ? 0 : undefined}
      >
        {children}
      </div>
    </>
  )
}
