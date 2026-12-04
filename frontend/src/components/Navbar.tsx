import React from "react";
import { Sidebar, SidebarProps } from "./Sidebar";

export interface NavbarProps extends SidebarProps {}

export const Navbar: React.FC<NavbarProps> = (props) => {
  return <Sidebar {...props} />;
};

export { Sidebar };
export default Navbar;
