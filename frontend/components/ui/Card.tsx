import { ReactNode } from 'react';

interface CardProps {
  children: ReactNode;
  className?: string;
  onClick?: () => void;
}

export default function Card({ children, className = '', onClick }: CardProps) {
  return (
    <div 
      className={`border border-gray-200 rounded-lg shadow-sm bg-white ${className}`}
      onClick={onClick}
    >
      {children}
    </div>
  );
}
