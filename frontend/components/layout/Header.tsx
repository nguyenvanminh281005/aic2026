'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { ListOrdered, Search } from 'lucide-react';


const navigation = [
  { href: '/search', label: 'Search', icon: Search },
  { href: '/trake', label: 'TRAKE', icon: ListOrdered },
];


export default function Header() {
  const pathname = usePathname();

  return (
    <header className="h-14 shrink-0 border-b border-gray-200 bg-white">
      <div className="mx-auto flex h-full max-w-[1600px] items-center justify-between px-4 sm:px-6">
        <Link href="/search" className="flex items-center gap-2 text-gray-950">
          <span className="flex h-8 w-8 items-center justify-center rounded-md bg-gray-950 text-sm font-bold text-white">
            G
          </span>
          <span className="text-sm font-semibold">goldenball</span>
        </Link>

        <nav className="flex h-full items-center gap-1" aria-label="Primary navigation">
          {navigation.map((item) => {
            const active = pathname === item.href || pathname.startsWith(`${item.href}/`);
            const Icon = item.icon;
            return (
              <Link
                key={item.href}
                href={item.href}
                title={item.label}
                className={`flex h-9 items-center gap-2 rounded-md px-3 text-sm font-medium transition-colors ${
                  active
                    ? 'bg-gray-900 text-white'
                    : 'text-gray-600 hover:bg-gray-100 hover:text-gray-950'
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                <span className="hidden sm:inline">{item.label}</span>
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
